"""KV-cache split dynamic HiDream-O1-Image Craft graphs (TextPrefill + 1D-mask Denoiser).

Splits HiDream's hybrid-mask transformer into:
1. One-shot causal ``text_prefill`` / ``reference_text_prefill`` (with DeepStack on layers 0..2)
   that writes per-layer HMFP8 (``g32e8``, ``4W64C``) K/V caches once per prompt.
2. Per-step dynamic ``denoiser`` / ``reference_denoiser`` using 4D ``native=True`` windowed
   QKV/Post with window-internal HMFP8 packing, direct packed ``xh2.KvCacheOp`` writes into the
   shared KV cache, and 1D-mask ``static_attention(tiles=(512, 512), head_tile=4)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import gcd
from typing import Any

import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmint

from tiiny_craft import (
    CheckpointBinding,
    RoPE,
    Tensor,
    add,
    concat,
    full,
    mul,
    nn,
    repeat_interleave,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_craft import static_attention as craft_static_attention
from tiiny_craft.runtime.dispatch import operation, register
from tiiny_export.exporters.common.craft.attention import pack_kv_if_hmfp8, packed_kv_cache, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.denoiser import (
    DenoiserConfig,
    DenoiserMLP,
)


def _lower_projection_sharding(value: ir.Value, *, axis: int) -> ir.Value:
    hmint.register_dialect(ir.Context.current)
    return hmint.PseudoOp([value.type], [value], cycles=1, layout_str="", sharding_axis=axis).result


@operation(_lower_projection_sharding)
def _projection_sharding(value: Tensor, *, axis: int) -> Tensor: ...


@register(_projection_sharding)
def _torch_projection_sharding(_, value: Tensor, *, axis: int) -> Tensor:
    del axis
    return value


@dataclass(frozen=True)
class CachePorts:
    """Per-layer persistent HMFP8 K/V cache port pair shared between prefill and denoiser."""

    key: Any
    value: Any


def make_hmfp8_cache_ports(heads: int, capacity: int, head_dim: int) -> CachePorts:
    """Declare aligned ``g32e8`` BHSD K (axis=3) and V (axis=2) cache ports."""
    shape = (1, heads, capacity, head_dim)
    return CachePorts(
        key=tir.CacheSpec(shape, "int8", role="k", packing=tir.Hmfp8Packing(3)),
        value=tir.CacheSpec(shape, "int8", role="v", packing=tir.Hmfp8Packing(2)),
    )


def hidream_cached_capacities(
    *,
    prefix_length: int,
    pixel_capacity: int,
) -> tuple[int, int, int]:
    """Compute aligned ``(padded_prefix, image_capacity, cache_capacity)`` shared by prefill & denoiser."""
    if prefix_length <= 0 or pixel_capacity <= 0:
        raise ValueError("prefix_length and pixel_capacity must be positive")
    align = 512 if (prefix_length + 1 + pixel_capacity) >= 512 else 64
    padded_prefix = ceil_multiple(prefix_length, align)
    image_capacity = ceil_multiple(1 + pixel_capacity, align)
    cache_capacity = ceil_multiple(prefix_length + image_capacity, align)
    return padded_prefix, image_capacity, cache_capacity


def _prefill_tiles(padded_prefix: int, cache_capacity: int) -> tuple[int, int]:
    if cache_capacity < 512 or padded_prefix < 512:
        return (64, 64)
    # XH2 cpp-v2 prelayout-K heuristic uses >= 4 query tiles (pre- vs post-2-core shard).
    # For padded_prefix in (1536, 3072], q_tile=512 triggers prelayout-K before sharding
    # but drops below 4 tiles after 2-core Q-sharding; q_tile=256 keeps both sides >= 4.
    if (padded_prefix - 1) // 512 >= 3 and (padded_prefix // 2 - 1) // 512 < 3 and padded_prefix % 256 == 0:
        return (256, 512)
    return (512, 512)


def _denoiser_attention_config(
    heads: int,
    head_dim: int,
    *,
    image_capacity: int,
    cache_capacity: int,
) -> tuple[tuple[int, int], int | None]:
    if cache_capacity < 512 or image_capacity < 512:
        tile = gcd(gcd(image_capacity, cache_capacity), 64)
        return (tile, tile), None
    tiles, head_tile = preferred_static_attention_config(heads, head_dim, capacity=cache_capacity, mask_2d=False)
    if image_capacity % tiles[0] != 0 or cache_capacity % tiles[1] != 0:
        return (512, 512), head_tile
    return tiles, head_tile


# ---------------------------------------------------------------------------
# Stage 1: One-shot causal Text / Reference-Prefix Prefill
# ---------------------------------------------------------------------------


class TextPrefillEntry(nn.Model):
    """Scale text/prefix embeddings and optionally pad to tile-aligned prefix length."""

    def __init__(self, config: DenoiserConfig, *, prefix_length: int, padded_prefix: int) -> None:
        self.pad = padded_prefix - prefix_length
        self.hidden_size = config.hidden_size
        self.scale_inv = 1.0 / config.hidden_state_scale

    def forward(self, text_embeds: Tensor) -> Tensor:
        hidden = mul(text_embeds, self.scale_inv)
        if self.pad > 0:
            hidden = concat((hidden, full((1, self.pad, self.hidden_size), 0.0, dtype="float16")), dim=1)
        return hidden


class DeepStackPrefixInject(nn.Model):
    """Add DeepStack visual residual onto ``[0, prefix_length)`` of the scaled prefix stream."""

    def __init__(self, *, prefix_length: int, padded_prefix: int, hidden_size: int, hidden_state_scale: float) -> None:
        self.prefix_length = prefix_length
        self.pad = padded_prefix - prefix_length
        self.hidden_size = hidden_size
        self.scale_inv = 1.0 / hidden_state_scale

    def forward(self, hidden: Tensor, deepstack_embed: Tensor) -> Tensor:
        scaled = mul(deepstack_embed, self.scale_inv)
        if self.pad == 0:
            return add(hidden, scaled)
        prefix = add(slice_tensor(hidden, 1, 0, self.prefix_length), scaled)
        tail = slice_tensor(hidden, 1, self.prefix_length, self.prefix_length + self.pad)
        return concat((prefix, tail), dim=1)


class TextPrefillLayer(nn.Model):
    """Single causal prefix layer writing HMFP8 K/V into persistent 4W64C cache ports."""

    def __init__(
        self,
        config: DenoiserConfig,
        *,
        padded_prefix: int,
        tiles: tuple[int, int],
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.padded_prefix = padded_prefix
        self.tiles = tiles
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.head_dim
        self.scale_inv = 1.0 / config.hidden_state_scale
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(
            config.hidden_size, self.heads * self.head_dim, bits=attention_bits, bias=False
        )
        self.self_attn.k_proj = nn.Linear(
            config.hidden_size, self.kv_heads * self.head_dim, bits=attention_bits, bias=False
        )
        self.self_attn.v_proj = nn.Linear(
            config.hidden_size, self.kv_heads * self.head_dim, bits=attention_bits, bias=False
        )
        self.self_attn.o_proj = nn.Linear(
            self.heads * self.head_dim, config.hidden_size, bits=attention_bits, bias=False
        )
        self.self_attn.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.mlp = DenoiserMLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor,
        past_len: Tensor,
        cur_len: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        s, h, kvh, hd = self.padded_prefix, self.heads, self.kv_heads, self.head_dim
        normed = self.input_layernorm(hidden)
        attn = self.self_attn
        q = transpose(attn.q_norm(reshape(attn.q_proj(normed), (1, s, h, hd))), (0, 2, 1, 3))
        k = transpose(attn.k_norm(reshape(attn.k_proj(normed), (1, s, kvh, hd))), (0, 2, 1, 3))
        v = transpose(reshape(attn.v_proj(normed), (1, s, kvh, hd)), (0, 2, 1, 3))
        cos4, sin4 = reshape(cos, (1, 1, s, hd)), reshape(sin, (1, 1, s, hd))
        q = mul(RoPE()(q, cos4, sin4), hd**-0.5)
        k = RoPE()(k, cos4, sin4)
        if self.groups > 1:
            k = repeat_interleave(k, self.groups, dim=1)
            v = repeat_interleave(v, self.groups, dim=1)
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        k_full = packed_kv_cache(k_packed, ports.key, valid_length=past_len, current_length=cur_len, bfp_axis=3)
        v_full = packed_kv_cache(
            v_packed,
            ports.value,
            valid_length=past_len,
            current_length=cur_len,
            bfp_axis=2,
            floor64=True,
        )
        ctx = craft_static_attention(
            q,
            k_full,
            v_full,
            mask,
            valid_kv_length=cur_len,
            valid_q_length=cur_len,
            tiles=self.tiles,
            prescaled=True,
        )
        merged = reshape(transpose(ctx, (0, 2, 1, 3)), (1, s, h * hd))
        # Replicate the context before sharding output channels to match the denoiser weights.
        context = _projection_sharding(merged, axis=0)
        projected = _projection_sharding(attn.o_proj(context), axis=2)
        hidden = add(hidden, mul(projected, self.scale_inv))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class TextPrefillExit(nn.Model):
    """Trim padded prefix hidden state back to logical ``prefix_length``."""

    def __init__(self, *, prefix_length: int) -> None:
        self.prefix_length = prefix_length

    def forward(self, hidden: Tensor) -> Tensor:
        return slice_tensor(hidden, 1, 0, self.prefix_length)


def _build_prefill_graph(
    config: DenoiserConfig,
    *,
    component: str,
    name: str,
    prefix_length: int,
    pixel_capacity: int,
    with_deepstack: bool,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> ComponentGraph:
    padded_prefix, _, cache_capacity = hidream_cached_capacities(
        prefix_length=prefix_length,
        pixel_capacity=pixel_capacity,
    )
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim
    tiles = _prefill_tiles(padded_prefix, cache_capacity)

    inputs: dict[str, tir.TensorSpec] = {
        "text_embeds": tir.TensorSpec((1, prefix_length, width)),
        "position_cos": tir.TensorSpec((1, padded_prefix, dim)),
        "position_sin": tir.TensorSpec((1, padded_prefix, dim)),
        "attention_mask": tir.TensorSpec((1, 1, padded_prefix, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    if with_deepstack:
        for idx in range(3):
            inputs[f"deepstack_visual_embed_{idx}"] = tir.TensorSpec((1, prefix_length, width))
    outputs = {"text_hidden": tir.TensorSpec((1, prefix_length, width))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    text_embeds = graph.input("text_embeds")
    position_cos = graph.input("position_cos")
    position_sin = graph.input("position_sin")
    attention_mask = graph.input("attention_mask")
    past_seq_length = graph.input("past_seq_length")
    current_input_length = graph.input("current_input_length")

    hidden = graph.call(
        builder.stage(TextPrefillEntry(config, prefix_length=prefix_length, padded_prefix=padded_prefix)),
        text_embeds,
        outputs=1,
    )
    ports = make_hmfp8_cache_ports(heads, cache_capacity, dim)

    if with_deepstack:
        inject_stage = builder.stage(
            DeepStackPrefixInject(
                prefix_length=prefix_length,
                padded_prefix=padded_prefix,
                hidden_size=width,
                hidden_state_scale=config.hidden_state_scale,
            )
        )
        for layer_idx in range(3):
            layer_stage = builder.stage(
                TextPrefillLayer(
                    config,
                    padded_prefix=padded_prefix,
                    tiles=tiles,
                    attention_bits=attn_bits,
                    ffn_bits=mlp_bits,
                ),
                prefix="model.language_model.layers",
                indices=(layer_idx,),
                layer_ports=ports,
            )
            hidden = graph.call(
                layer_stage,
                hidden,
                position_cos,
                position_sin,
                attention_mask,
                past_seq_length,
                current_input_length,
                outputs=(hidden,),
            )
            ds_embed = graph.input(f"deepstack_visual_embed_{layer_idx}")
            hidden = graph.call(inject_stage, hidden, ds_embed, outputs=(hidden,))
        tail_count = config.num_hidden_layers - 3
        tail_stage = builder.stage(
            TextPrefillLayer(
                config,
                padded_prefix=padded_prefix,
                tiles=tiles,
                attention_bits=attn_bits,
                ffn_bits=mlp_bits,
            ),
            prefix="model.language_model.layers",
            indices=range(3, config.num_hidden_layers),
            layer_ports=ports,
        )
        with graph.loop(tail_count) as layer:
            hidden = graph.call(
                tail_stage,
                hidden,
                position_cos,
                position_sin,
                attention_mask,
                past_seq_length,
                current_input_length,
                outputs=(hidden,),
                layer=layer,
            )
    else:
        layer_stage = builder.stage(
            TextPrefillLayer(
                config,
                padded_prefix=padded_prefix,
                tiles=tiles,
                attention_bits=attn_bits,
                ffn_bits=mlp_bits,
            ),
            prefix="model.language_model.layers",
            indices=range(config.num_hidden_layers),
            layer_ports=ports,
        )
        with graph.loop(config.num_hidden_layers) as layer:
            hidden = graph.call(
                layer_stage,
                hidden,
                position_cos,
                position_sin,
                attention_mask,
                past_seq_length,
                current_input_length,
                outputs=(hidden,),
                layer=layer,
            )

    if padded_prefix != prefix_length:
        hidden = graph.call(builder.stage(TextPrefillExit(prefix_length=prefix_length)), hidden, outputs=1)
    return builder.finish(name, component, graph.build({"text_hidden": hidden}), inputs, outputs)


def build_text_prefill(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 1024,
    image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the one-shot T2I causal text prefill graph populating the shared HMFP8 KV cache."""
    _, _, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=image_token_capacity,
    )
    return _build_prefill_graph(
        config,
        component="text_prefill",
        name=f"text_prefill_t{text_sequence_length}_c{cache_capacity}",
        prefix_length=text_sequence_length,
        pixel_capacity=image_token_capacity,
        with_deepstack=False,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def build_reference_text_prefill(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 2560,
    target_image_token_capacity: int = 4224,
    reference_image_token_capacity: int = 10240,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the one-shot reference-edit prefix prefill graph (with DeepStack layers 0..2)."""
    if target_image_token_capacity <= 0 or reference_image_token_capacity <= 0:
        raise ValueError("reference prefill image capacities must be positive")
    pixel_capacity = target_image_token_capacity + reference_image_token_capacity
    _, _, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
    )
    return _build_prefill_graph(
        config,
        component="reference_text_prefill",
        name=f"reference_text_prefill_t{text_sequence_length}_c{cache_capacity}",
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
        with_deepstack=True,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


# ---------------------------------------------------------------------------
# Stage 2: Per-step 1D-mask Dynamic Image Denoiser (Scheme A-v2)
# ---------------------------------------------------------------------------


class ImageDenoiserEntry(nn.Model):
    """Project timestep + pixel patches and pack ``[timestep, pixels, pad]`` to aligned image capacity."""

    def __init__(self, config: DenoiserConfig, *, pixel_capacity: int, image_capacity: int, bits: int) -> None:
        self.pad = image_capacity - (1 + pixel_capacity)
        self.hidden_size = config.hidden_size
        self.scale_inv = 1.0 / config.hidden_state_scale
        self.t_embedder1 = nn.Module()
        self.t_embedder1.mlp = nn.Module()
        setattr(
            self.t_embedder1.mlp,
            "0",
            nn.Linear(config.timestep_frequency_dim, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.t_embedder1.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )
        self.x_embedder = nn.Module()
        self.x_embedder.proj1 = nn.Linear(config.patch_dim, config.bottleneck_dim, bits=bits, bias=False)
        self.x_embedder.proj2 = nn.Linear(config.bottleneck_dim, config.hidden_size, bits=bits, bias=True)

    def forward(self, pixel_patches: Tensor, timestep_frequency: Tensor) -> Tensor:
        t_fc1 = getattr(self.t_embedder1.mlp, "0")
        t_fc2 = getattr(self.t_embedder1.mlp, "2")
        t_emb = reshape(t_fc2(silu(t_fc1(timestep_frequency))), (1, 1, self.hidden_size))
        p_emb = self.x_embedder.proj2(self.x_embedder.proj1(pixel_patches))
        hidden = mul(concat((t_emb, p_emb), dim=1), self.scale_inv)
        if self.pad > 0:
            hidden = concat((hidden, full((1, self.pad, self.hidden_size), 1.0, dtype="float16")), dim=1)
        return hidden


class HiDreamWindowQKV(nn.Model):
    """Windowed 4D image QKV with window-internal HMFP8 packing (eliminates full-capacity casts/transposes)."""

    def __init__(self, config: DenoiserConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.head_dim
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bits=bits, bias=False)
        self.self_attn.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.self_attn.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.self_attn.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s, h, kvh, hd = self.window, self.heads, self.kv_heads, self.head_dim
        normed = self.input_layernorm(hidden)
        attn = self.self_attn
        q = transpose(attn.q_norm(reshape(attn.q_proj(normed), (1, s, h, hd))), (0, 2, 1, 3))
        k = transpose(attn.k_norm(reshape(attn.k_proj(normed), (1, s, kvh, hd))), (0, 2, 1, 3))
        v = transpose(reshape(attn.v_proj(normed), (1, s, kvh, hd)), (0, 2, 1, 3))
        cos4, sin4 = reshape(cos, (1, 1, s, hd)), reshape(sin, (1, 1, s, hd))
        q = mul(RoPE()(q, cos4, sin4), hd**-0.5)
        k = RoPE()(k, cos4, sin4)
        if self.groups > 1:
            k = repeat_interleave(k, self.groups, dim=1)
            v = repeat_interleave(v, self.groups, dim=1)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class CachedStaticAttention(nn.Model):
    """Direct packed ``xh2.KvCacheOp`` update + 1D-mask ``static_attention`` with ``head_tile=4``."""

    def __init__(self, *, tiles: tuple[int, int], head_tile: int | None) -> None:
        self.tiles = tiles
        self.head_tile = head_tile

    def forward(
        self,
        query: Tensor,
        key_packed: Tensor,
        value_packed: Tensor,
        mask: Tensor,
        past_len: Tensor,
        active_img_len: Tensor,
        kv_store_len: Tensor,
        total_len: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        k_full = packed_kv_cache(
            key_packed,
            ports.key,
            valid_length=past_len,
            current_length=active_img_len,
            bfp_axis=3,
        )
        v_full = packed_kv_cache(
            value_packed,
            ports.value,
            valid_length=past_len,
            current_length=kv_store_len,
            bfp_axis=2,
            floor64=True,
        )
        return craft_static_attention(
            query,
            k_full,
            v_full,
            mask,
            valid_kv_length=total_len,
            valid_q_length=active_img_len,
            tiles=self.tiles,
            head_tile=self.head_tile,
            prescaled=True,
        )


class HiDreamWindowPost(nn.Model):
    """Windowed 4D context transpose + ``o_proj`` + MLP."""

    def __init__(
        self,
        config: DenoiserConfig,
        *,
        window: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale_inv = 1.0 / config.hidden_state_scale
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(
            self.heads * self.head_dim, config.hidden_size, bits=attention_bits, bias=False
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.mlp = DenoiserMLP(config, bits=ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.heads * self.head_dim))
        hidden = add(hidden, mul(self.self_attn.o_proj(merged), self.scale_inv))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class ImageDenoiserHead(nn.Model):
    """Project target image slice ``[1, 1 + target_image_token_capacity)`` to pixel velocity."""

    def __init__(self, config: DenoiserConfig, *, target_image_token_capacity: int, bits: int) -> None:
        self.image_end = 1 + target_image_token_capacity
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.norm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.final_layer2 = nn.Module()
        self.final_layer2.linear = nn.Linear(config.hidden_size, config.patch_dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.language_model.norm.weight"),
                "final_layer2.linear.weight": CheckpointBinding("model.final_layer2.linear.weight"),
                "final_layer2.linear.bias": CheckpointBinding("model.final_layer2.linear.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_layer2.linear(self.norm(slice_tensor(hidden, 1, 1, self.image_end)))


def _build_cached_denoiser_graph(
    config: DenoiserConfig,
    *,
    component: str,
    name: str,
    text_sequence_length: int,
    target_image_token_capacity: int,
    reference_image_token_capacity: int,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> ComponentGraph:
    pixel_capacity = target_image_token_capacity + reference_image_token_capacity
    _, image_capacity, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
    )
    window = gcd(image_capacity, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim

    inputs: dict[str, tir.TensorSpec] = {
        "pixel_patches": tir.TensorSpec((1, pixel_capacity, config.patch_dim)),
        "timestep_frequency": tir.TensorSpec((1, config.timestep_frequency_dim)),
        "position_cos": tir.TensorSpec((1, image_capacity, dim)),
        "position_sin": tir.TensorSpec((1, image_capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
        "kv_store_length": tir.TensorSpec((1,), "int32"),
        "total_active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"x_pred": tir.TensorSpec((1, target_image_token_capacity, config.patch_dim))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        pixel_patches,
        timestep_frequency,
        position_cos,
        position_sin,
        attention_mask,
        past_seq_length,
        active_image_tokens,
        kv_store_length,
        total_active_tokens,
    ) = graph.inputs

    state = graph.buffer(tir.TensorSpec((1, image_capacity, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, image_capacity, width)), name="residual_workspace")
    qkv_shape = (1, heads, image_capacity, dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")

    entry = builder.stage(
        ImageDenoiserEntry(config, pixel_capacity=pixel_capacity, image_capacity=image_capacity, bits=bits),
        "model",
    )
    graph.call(entry, pixel_patches, timestep_frequency, outputs=(graph.view(state, (1, image_capacity, width)),))

    attn_tiles, attn_head_tile = _denoiser_attention_config(
        heads,
        dim,
        image_capacity=image_capacity,
        cache_capacity=cache_capacity,
    )
    ports = make_hmfp8_cache_ports(heads, cache_capacity, dim)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        qkv_stage = builder.stage(
            HiDreamWindowQKV(config, window=window, bits=attn_bits),
            prefix="model.language_model.layers",
            indices=indices,
        )
        attn_stage = replace(
            builder.stage(
                CachedStaticAttention(tiles=attn_tiles, head_tile=attn_head_tile),
                layer_ports=ports,
            ),
            native_io=True,
            codegen_backend="cpp-v2",
        )
        post_stage = builder.stage(
            HiDreamWindowPost(config, window=window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="model.language_model.layers",
            indices=indices,
        )
        with graph.loop(active_image_tokens, capacity=image_capacity // window, tile=window) as win:
            graph.call(
                qkv_stage,
                graph.view(source, (1, window, width), axis=1, index=win),
                graph.view(position_cos, (1, window, dim), axis=1, index=win),
                graph.view(position_sin, (1, window, dim), axis=1, index=win),
                outputs=tuple(graph.view(buf, (1, heads, window, dim), axis=2, index=win) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attn_stage,
            *qkv,
            attention_mask,
            past_seq_length,
            active_image_tokens,
            kv_store_length,
            total_active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_image_tokens, capacity=image_capacity // window, tile=window) as win:
            graph.call(
                post_stage,
                graph.view(source, (1, window, width), axis=1, index=win),
                graph.view(context, (1, heads, window, dim), axis=2, index=win),
                outputs=(graph.view(target, (1, window, width), axis=1, index=win),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_hidden_layers), state, residual, emit_layer)
    head = builder.stage(ImageDenoiserHead(config, target_image_token_capacity=target_image_token_capacity, bits=bits))
    x_pred = graph.call(head, hidden, outputs=1)
    return builder.finish(name, component, graph.build({"x_pred": x_pred}), inputs, outputs)


def build_dynamic_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 1024,
    image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the per-step 1D-mask cached T2I denoiser graph (consumes ``text_prefill`` KV cache)."""
    if text_sequence_length <= 0 or image_token_capacity <= 0:
        raise ValueError("text_sequence_length and image_token_capacity must be positive")
    return _build_cached_denoiser_graph(
        config,
        component="denoiser",
        name=f"denoiser_t{text_sequence_length}_i{image_token_capacity}",
        text_sequence_length=text_sequence_length,
        target_image_token_capacity=image_token_capacity,
        reference_image_token_capacity=0,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def build_dynamic_reference_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 2560,
    target_image_token_capacity: int = 4224,
    reference_image_token_capacity: int = 10240,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the per-step 1D-mask cached reference denoiser (consumes ``reference_text_prefill`` KV cache)."""
    if text_sequence_length <= 0 or target_image_token_capacity <= 0 or reference_image_token_capacity <= 0:
        raise ValueError("reference denoiser capacities must be positive")
    return _build_cached_denoiser_graph(
        config,
        component="reference_denoiser",
        name=f"reference_denoiser_t{text_sequence_length}_i{target_image_token_capacity}_r{reference_image_token_capacity}",
        text_sequence_length=text_sequence_length,
        target_image_token_capacity=target_image_token_capacity,
        reference_image_token_capacity=reference_image_token_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
