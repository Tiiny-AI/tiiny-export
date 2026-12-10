"""HiDream-O1-Image Dev denoiser config, prefill/denoiser blocks, and windowed schedules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any, Generic, TypeVar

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
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


T = TypeVar("T")

DEFAULT_HIDDEN_STATE_SCALE = 32.0


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    """Per-layer persistent HMFP8 K/V cache port pair shared between prefill and denoiser."""

    key: T
    value: T


@dataclass(frozen=True)
class DenoiserConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    patch_size: int = 32
    in_channels: int = 3
    timestep_frequency_dim: int = 256
    hidden_state_scale: float = DEFAULT_HIDDEN_STATE_SCALE

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * self.in_channels

    @property
    def bottleneck_dim(self) -> int:
        return self.hidden_size // 4

    @classmethod
    def from_dict(cls, config: dict) -> DenoiserConfig:
        text_cfg = config.get("text_config", config)
        values = {name: text_cfg[name] for name in cls.__dataclass_fields__ if name in text_cfg}
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
            <= 0
        ):
            raise ValueError("HiDream denoiser dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("HiDream denoiser requires integral GQA and 64-aligned head_dim")
        if self.num_hidden_layers < 4:
            raise ValueError("HiDream denoiser requires at least 4 layers for DeepStack injection")
        if self.hidden_state_scale <= 0:
            raise ValueError("hidden_state_scale must be positive")


class TimestepMLP(nn.Module):
    def __init__(self, frequency_dim: int, hidden_size: int, bits: int) -> None:
        self.fc1 = nn.Linear(frequency_dim, hidden_size, bits=bits, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "fc1.weight": CheckpointBinding("0.weight"),
                "fc1.bias": CheckpointBinding("0.bias"),
                "fc2.weight": CheckpointBinding("2.weight"),
                "fc2.bias": CheckpointBinding("2.bias"),
            }
        )

    def forward(self, frequency: Tensor) -> Tensor:
        return self.fc2(silu(self.fc1(frequency)))


class TimestepEmbedder(nn.Module):
    def __init__(self, frequency_dim: int, hidden_size: int, bits: int) -> None:
        self.mlp = TimestepMLP(frequency_dim, hidden_size, bits)

    def forward(self, frequency: Tensor) -> Tensor:
        return self.mlp(frequency)


class PatchEmbedder(nn.Module):
    def __init__(self, patch_dim: int, bottleneck_dim: int, hidden_size: int, bits: int) -> None:
        self.proj1 = nn.Linear(patch_dim, bottleneck_dim, bits=bits, bias=False)
        self.proj2 = nn.Linear(bottleneck_dim, hidden_size, bits=bits, bias=True)

    def forward(self, pixel_patches: Tensor) -> Tensor:
        return self.proj2(self.proj1(pixel_patches))


class FinalProjection(nn.Module):
    def __init__(self, hidden_size: int, patch_dim: int, bits: int) -> None:
        self.linear = nn.Linear(hidden_size, patch_dim, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "linear.weight": CheckpointBinding("model.final_layer2.linear.weight", absolute=True),
                "linear.bias": CheckpointBinding("model.final_layer2.linear.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear(hidden)


class DenoiserMLP(nn.Module):
    def __init__(self, config: DenoiserConfig, *, bits: int) -> None:
        self.scale_inv = 1.0 / config.hidden_state_scale
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gate = mul(silu(self.gate_proj(hidden)), self.scale_inv)
        return self.down_proj(mul(gate, self.up_proj(hidden)))


def _lower_projection_sharding(value: ir.Value, *, axis: int) -> ir.Value:
    hmint.register_dialect(ir.Context.current)
    return hmint.PseudoOp([value.type], [value], cycles=1, layout_str="", sharding_axis=axis).result


@operation(_lower_projection_sharding)
def _projection_sharding(value: Tensor, *, axis: int) -> Tensor: ...


@register(_projection_sharding)
def _torch_projection_sharding(_, value: Tensor, *, axis: int) -> Tensor:
    del axis
    return value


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


class DenoiserPrefillAttention(nn.Module):
    """Causal prefill self-attention writing HMFP8 K/V into persistent 4W64C cache ports."""

    def __init__(
        self,
        config: DenoiserConfig,
        *,
        padded_prefix: int,
        tiles: tuple[int, int],
        bits: int,
    ) -> None:
        self.padded_prefix = padded_prefix
        self.tiles = tiles
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = RoPE()

    def forward(
        self,
        normed: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor,
        past_len: Tensor,
        cur_len: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, kvh, hd = self.padded_prefix, self.heads, self.kv_heads, self.head_dim
        q_normed = self.q_norm(reshape(self.q_proj(normed), (1, s, h, hd)))
        k_normed = self.k_norm(reshape(self.k_proj(normed), (1, s, kvh, hd)))
        q = transpose(q_normed, (0, 2, 1, 3))
        k = transpose(k_normed, (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, s, kvh, hd)), (0, 2, 1, 3))

        cos4 = reshape(cos, (1, 1, s, hd))
        sin4 = reshape(sin, (1, 1, s, hd))
        q = mul(self.rope(q, cos4, sin4), hd**-0.5)
        k = self.rope(k, cos4, sin4)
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
        return _projection_sharding(self.o_proj(context), axis=2)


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
        self.scale_inv = 1.0 / config.hidden_state_scale
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.self_attn = DenoiserPrefillAttention(
            config,
            padded_prefix=padded_prefix,
            tiles=tiles,
            bits=attention_bits,
        )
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
        ports: CachePorts[Tensor],
    ) -> Tensor:
        normed = self.input_layernorm(hidden)
        projected = self.self_attn(normed, cos, sin, mask, past_len, cur_len, ports)
        hidden = add(hidden, mul(projected, self.scale_inv))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class TextPrefillExit(nn.Model):
    """Trim padded prefix hidden state back to logical ``prefix_length``."""

    def __init__(self, *, prefix_length: int) -> None:
        self.prefix_length = prefix_length

    def forward(self, hidden: Tensor) -> Tensor:
        return slice_tensor(hidden, 1, 0, self.prefix_length)


def compose_prefill(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: DenoiserConfig,
    *,
    text_embeds: tir.TensorHandle,
    position_cos: tir.TensorHandle,
    position_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    deepstack_visual_embeds: tuple[tir.TensorHandle, ...],
    ports: CachePorts[tir.CacheSpec],
    prefix_length: int,
    padded_prefix: int,
    cache_capacity: int,
    attention_bits: int,
    ffn_bits: int,
) -> tir.TensorHandle:
    """Register stages and wire the causal prefix prefill loop."""
    width = config.hidden_size
    tiles = _prefill_tiles(padded_prefix, cache_capacity)

    hidden = graph.call(
        builder.stage(TextPrefillEntry(config, prefix_length=prefix_length, padded_prefix=padded_prefix)),
        text_embeds,
        outputs=1,
    )

    if deepstack_visual_embeds:
        if len(deepstack_visual_embeds) != 3:
            raise ValueError("DeepStack prefill expects 3 visual residual tensors")
        inject_stage = builder.stage(
            DeepStackPrefixInject(
                prefix_length=prefix_length,
                padded_prefix=padded_prefix,
                hidden_size=width,
                hidden_state_scale=config.hidden_state_scale,
            )
        )
        for layer_idx, ds_embed in enumerate(deepstack_visual_embeds):
            layer_stage = builder.stage(
                TextPrefillLayer(
                    config,
                    padded_prefix=padded_prefix,
                    tiles=tiles,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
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
            hidden = graph.call(inject_stage, hidden, ds_embed, outputs=(hidden,))
        tail_count = config.num_hidden_layers - 3
        tail_stage = builder.stage(
            TextPrefillLayer(
                config,
                padded_prefix=padded_prefix,
                tiles=tiles,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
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
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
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
    return hidden


# ---------------------------------------------------------------------------
# Stage 2: Per-step 1D-mask Dynamic Image Denoiser (Scheme A-v2)
# ---------------------------------------------------------------------------


class ImageDenoiserEntry(nn.Model):
    """Project timestep + pixel patches and pack ``[timestep, pixels, pad]`` to aligned image capacity."""

    def __init__(self, config: DenoiserConfig, *, pixel_capacity: int, image_capacity: int, bits: int) -> None:
        self.pad = image_capacity - (1 + pixel_capacity)
        self.hidden_size = config.hidden_size
        self.scale_inv = 1.0 / config.hidden_state_scale
        self.t_embedder1 = TimestepEmbedder(config.timestep_frequency_dim, config.hidden_size, bits)
        self.x_embedder = PatchEmbedder(config.patch_dim, config.bottleneck_dim, config.hidden_size, bits)

    def forward(self, pixel_patches: Tensor, timestep_frequency: Tensor) -> Tensor:
        t_emb = reshape(self.t_embedder1(timestep_frequency), (1, 1, self.hidden_size))
        p_emb = self.x_embedder(pixel_patches)
        hidden = mul(concat((t_emb, p_emb), dim=1), self.scale_inv)
        if self.pad > 0:
            hidden = concat((hidden, full((1, self.pad, self.hidden_size), 1.0, dtype="float16")), dim=1)
        return hidden


class WindowQKVAttention(nn.Module):
    """Windowed 4D image QKV projections, Q/K norms, RoPE, and HMFP8 packing."""

    def __init__(self, config: DenoiserConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = RoPE()

    def forward(self, normed: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s, h, kvh, hd = self.window, self.heads, self.kv_heads, self.head_dim
        q_normed = self.q_norm(reshape(self.q_proj(normed), (1, s, h, hd)))
        k_normed = self.k_norm(reshape(self.k_proj(normed), (1, s, kvh, hd)))
        q = transpose(q_normed, (0, 2, 1, 3))
        k = transpose(k_normed, (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, s, kvh, hd)), (0, 2, 1, 3))

        cos4 = reshape(cos, (1, 1, s, hd))
        sin4 = reshape(sin, (1, 1, s, hd))
        q = mul(self.rope(q, cos4, sin4), hd**-0.5)
        k = self.rope(k, cos4, sin4)
        if self.groups > 1:
            k = repeat_interleave(k, self.groups, dim=1)
            v = repeat_interleave(v, self.groups, dim=1)
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k_packed, v_packed


class HiDreamWindowQKV(nn.Model):
    """Windowed 4D image QKV with window-internal HMFP8 packing (eliminates full-capacity casts/transposes)."""

    def __init__(self, config: DenoiserConfig, *, window: int, bits: int) -> None:
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.self_attn = WindowQKVAttention(config, window=window, bits=bits)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.self_attn(self.input_layernorm(hidden), cos, sin)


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
        ports: CachePorts[Tensor],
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


class DenoiserOutAttention(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, bits: int) -> None:
        self.o_proj = nn.Linear(in_features, hidden_size, bits=bits, bias=False)

    def forward(self, merged: Tensor) -> Tensor:
        return self.o_proj(merged)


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
        self.self_attn = DenoiserOutAttention(self.heads * self.head_dim, config.hidden_size, attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.mlp = DenoiserMLP(config, bits=ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.heads * self.head_dim))
        hidden = add(hidden, mul(self.self_attn(merged), self.scale_inv))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class ImageDenoiserHead(nn.Model):
    """Project target image slice ``[1, 1 + target_image_token_capacity)`` to pixel velocity."""

    def __init__(self, config: DenoiserConfig, *, target_image_token_capacity: int, bits: int) -> None:
        self.image_end = 1 + target_image_token_capacity
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.norm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.final_layer2 = FinalProjection(config.hidden_size, config.patch_dim, bits)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("model.language_model.norm.weight")})

    def forward(self, hidden: Tensor) -> Tensor:
        target_hidden = slice_tensor(hidden, 1, 1, self.image_end)
        return self.final_layer2(self.norm(target_hidden))


def compose_cached_denoiser(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: DenoiserConfig,
    *,
    pixel_patches: tir.TensorHandle,
    timestep_frequency: tir.TensorHandle,
    position_cos: tir.TensorHandle,
    position_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    kv_store_length: tir.TensorHandle,
    total_active_tokens: tir.TensorHandle,
    ports: CachePorts[tir.CacheSpec],
    pixel_capacity: int,
    image_capacity: int,
    cache_capacity: int,
    target_image_token_capacity: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
) -> tir.TensorHandle:
    """Wire the windowed 1D-mask dynamic denoiser schedule over explicit workspace buffers."""
    window = gcd(image_capacity, 512)
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim

    state = graph.buffer(tir.TensorSpec((1, image_capacity, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, image_capacity, width)), name="residual_workspace")
    qkv_shape = (1, heads, image_capacity, dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"),
            ("query", "key", "value"),
            strict=True,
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

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        qkv_stage = builder.stage(
            HiDreamWindowQKV(config, window=window, bits=attention_bits),
            prefix="model.language_model.layers",
            indices=indices,
        )
        attn_stage = builder.stage(
            CachedStaticAttention(tiles=attn_tiles, head_tile=attn_head_tile),
            layer_ports=ports,
            native_io=True,
        )
        post_stage = builder.stage(
            HiDreamWindowPost(config, window=window, attention_bits=attention_bits, ffn_bits=ffn_bits),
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
    return graph.call(head, hidden, outputs=1)
