"""Anima CosmosTransformer3DModel config, RoPE tables, windowed blocks, and graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    QuantizationPolicy,
    RoPE,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    concat,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


DEFAULT_STREAM_SCALE = 0.125


@dataclass(frozen=True)
class TransformerConfig:
    in_channels: int = 16
    out_channels: int = 16
    num_attention_heads: int = 16
    attention_head_dim: int = 128
    num_layers: int = 28
    mlp_ratio: float = 4.0
    text_embed_dim: int = 1024
    adaln_lora_dim: int = 256
    patch_size: tuple[int, int, int] = (1, 2, 2)
    rope_scale: tuple[float, float, float] = (1.0, 4.0, 4.0)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "patch_size" in values:
            values["patch_size"] = tuple(int(v) for v in values["patch_size"])
        if "rope_scale" in values:
            values["rope_scale"] = tuple(float(v) for v in values["rope_scale"])
        return cls(**values)

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def ffn_dim(self) -> int:
        return int(self.hidden_size * self.mlp_ratio)

    @property
    def patch_in_dim(self) -> int:
        p_t, p_h, p_w = self.patch_size
        return (self.in_channels + 1) * p_t * p_h * p_w

    @property
    def patch_out_dim(self) -> int:
        p_t, p_h, p_w = self.patch_size
        return self.out_channels * p_t * p_h * p_w

    @property
    def rope_dims(self) -> tuple[int, int, int]:
        dim_h = self.attention_head_dim // 6 * 2
        dim_w = self.attention_head_dim // 6 * 2
        dim_t = self.attention_head_dim - dim_h - dim_w
        return (dim_t, dim_h, dim_w)

    @property
    def ntk_factors(self) -> tuple[float, float, float]:
        dims = self.rope_dims
        return tuple(scale ** (dim / (dim - 2)) for scale, dim in zip(self.rope_scale, dims, strict=True))

    def __post_init__(self) -> None:
        if (
            min(self.in_channels, self.out_channels, self.num_attention_heads, self.attention_head_dim, self.num_layers)
            <= 0
        ):
            raise ValueError("transformer dimensions must be positive")
        if self.attention_head_dim % 64 or self.hidden_size % 64:
            raise ValueError("attention_head_dim and hidden_size must be multiples of 64")
        if self.patch_size != (1, 2, 2):
            raise ValueError("Anima transformer expects patch_size=(1, 2, 2)")


@dataclass(frozen=True)
class CosmosRopeAxisTable:
    length: int
    dim: int
    ntk_factor: float
    sine: bool

    def build(self) -> np.ndarray:
        positions = torch.arange(self.length, dtype=torch.float32)
        dim_range = torch.arange(0, self.dim, 2, dtype=torch.float32)[: self.dim // 2] / self.dim
        freqs = torch.outer(positions, 1.0 / ((10000.0 * self.ntk_factor) ** dim_range))
        values = freqs.sin() if self.sine else freqs.cos()
        return values.to(torch.float16).numpy()


def scale_transforms(factor: float) -> tuple[TensorTransform, ...]:
    if factor == 1.0:
        return ()
    return (TensorTransform.scale(factor),)


class CosmosFFN(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int, stream_scale: float) -> None:
        self.proj_in = nn.Linear(config.hidden_size, config.ffn_dim, bits=bits, bias=False)
        self.proj_out = nn.Linear(config.ffn_dim, config.hidden_size, bits=bits, bias=False)
        self._configure_bindings(stream_scale)

    def _configure_bindings(self, stream_scale: float) -> None:
        self.set_checkpoint_bindings(
            {
                "proj_in.weight": CheckpointBinding("net.0.proj.weight"),
                "proj_out.weight": CheckpointBinding("net.2.weight", scale_transforms(stream_scale)),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.proj_out(gelu(self.proj_in(hidden), approximate=False))


class AnimaTimePrep(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.t_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.t_linear_2 = nn.Linear(config.hidden_size, config.hidden_size * 3, bits=bits, bias=False)
        self.t_norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "t_linear_1.weight": CheckpointBinding("core.time_embed.t_embedder.linear_1.weight"),
                "t_linear_2.weight": CheckpointBinding("core.time_embed.t_embedder.linear_2.weight"),
                "t_norm.weight": CheckpointBinding("core.time_embed.norm.weight"),
            }
        )

    def forward(self, timesteps_proj: Tensor) -> tuple[Tensor, Tensor]:
        return self.t_norm(timesteps_proj), self.t_linear_2(silu(self.t_linear_1(timesteps_proj)))


class AnimaRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        max_position_t: int,
        max_position_h: int,
        max_position_w: int,
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.attention_head_dim
        dim_t, dim_h, dim_w = config.rope_dims
        ntk_t, ntk_h, ntk_w = config.ntk_factors

        self.rope_t_cos = DerivedConstant(
            "transformer.rope.t_cos",
            (max_position_t, dim_t // 2),
            "float16",
            CosmosRopeAxisTable(max_position_t, dim_t, ntk_t, False),
        )
        self.rope_t_sin = DerivedConstant(
            "transformer.rope.t_sin",
            (max_position_t, dim_t // 2),
            "float16",
            CosmosRopeAxisTable(max_position_t, dim_t, ntk_t, True),
        )
        self.rope_h_cos = DerivedConstant(
            "transformer.rope.h_cos",
            (max_position_h, dim_h // 2),
            "float16",
            CosmosRopeAxisTable(max_position_h, dim_h, ntk_h, False),
        )
        self.rope_h_sin = DerivedConstant(
            "transformer.rope.h_sin",
            (max_position_h, dim_h // 2),
            "float16",
            CosmosRopeAxisTable(max_position_h, dim_h, ntk_h, True),
        )
        self.rope_w_cos = DerivedConstant(
            "transformer.rope.w_cos",
            (max_position_w, dim_w // 2),
            "float16",
            CosmosRopeAxisTable(max_position_w, dim_w, ntk_w, False),
        )
        self.rope_w_sin = DerivedConstant(
            "transformer.rope.w_sin",
            (max_position_w, dim_w // 2),
            "float16",
            CosmosRopeAxisTable(max_position_w, dim_w, ntk_w, True),
        )

    def forward(self, image_position_ids: Tensor) -> tuple[Tensor, Tensor]:
        pos_flat = reshape(image_position_ids, (self.total_tokens, 3))
        idx_t = reshape(slice_tensor(pos_flat, -1, 0, 1), (self.total_tokens,))
        idx_h = reshape(slice_tensor(pos_flat, -1, 1, 2), (self.total_tokens,))
        idx_w = reshape(slice_tensor(pos_flat, -1, 2, 3), (self.total_tokens,))

        t_cos = gather(self.rope_t_cos.value(), idx_t, dim=0)
        h_cos = gather(self.rope_h_cos.value(), idx_h, dim=0)
        w_cos = gather(self.rope_w_cos.value(), idx_w, dim=0)
        t_sin = gather(self.rope_t_sin.value(), idx_t, dim=0)
        h_sin = gather(self.rope_h_sin.value(), idx_h, dim=0)
        w_sin = gather(self.rope_w_sin.value(), idx_w, dim=0)

        cos_cat = concat((t_cos, h_cos, w_cos, t_cos, h_cos, w_cos), dim=-1)
        sin_cat = concat((t_sin, h_sin, w_sin, t_sin, h_sin, w_sin), dim=-1)
        cos = reshape(cos_cat, (1, self.total_tokens, 1, self.head_dim))
        sin = reshape(sin_cat, (1, self.total_tokens, 1, self.head_dim))
        return cos, sin


class AnimaImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, *, bits: int, stream_scale: float) -> None:
        patch_prec = None if config.patch_in_dim % 64 else QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.patch_proj = nn.Linear(config.patch_in_dim, config.hidden_size, precision=patch_prec, bias=False)
        self._configure_bindings(stream_scale)

    def _configure_bindings(self, stream_scale: float) -> None:
        self.set_checkpoint_bindings(
            {
                "patch_proj.weight": CheckpointBinding(
                    "core.patch_embed.proj.weight", scale_transforms(stream_scale)
                ),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return self.patch_proj(image_tokens)


class AdaLNModulation(nn.Module):
    def __init__(self, hidden_size: int, lora_dim: int, bits: int) -> None:
        self.linear_1 = nn.Linear(hidden_size, lora_dim, bits=bits, bias=False)
        self.linear_2 = nn.Linear(lora_dim, hidden_size * 3, bits=bits, bias=False)

    def forward(self, activated_t: Tensor, temb: Tensor) -> Tensor:
        return add(self.linear_2(self.linear_1(activated_t)), temb)


class CrossAttentionKV(nn.Module):
    def __init__(self, config: TransformerConfig, text_tokens: int, bits: int) -> None:
        self.text_tokens = text_tokens
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d = config.hidden_size
        self.to_k = nn.Linear(config.text_embed_dim, d, bits=bits, bias=False)
        self.to_v = nn.Linear(config.text_embed_dim, d, bits=bits, bias=False)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, context: Tensor) -> tuple[Tensor, Tensor]:
        kv_shape = (1, self.text_tokens, self.heads, self.head_dim)
        key = self.norm_k(reshape(self.to_k(context), kv_shape))
        cross_k = transpose(key, (0, 2, 3, 1))
        cross_v = transpose(reshape(self.to_v(context), kv_shape), (0, 2, 1, 3))
        return cross_k, cross_v


class AnimaLayerSetup(nn.Model):
    """Per-layer AdaLN modulation + text cross-attention K/V projection (once per layer)."""

    def __init__(self, config: TransformerConfig, text_tokens: int, *, bits: int, attention_bits: int) -> None:
        d, lora = config.hidden_size, config.adaln_lora_dim
        self.norm1 = AdaLNModulation(d, lora, bits)
        self.norm2 = AdaLNModulation(d, lora, bits)
        self.norm3 = AdaLNModulation(d, lora, bits)
        self.attn2 = CrossAttentionKV(config, text_tokens, attention_bits)

    def forward(
        self, context: Tensor, embedded_t: Tensor, temb: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        activated_t = silu(embedded_t)
        mod1 = self.norm1(activated_t, temb)
        mod2 = self.norm2(activated_t, temb)
        mod3 = self.norm3(activated_t, temb)
        cross_k, cross_v = self.attn2(context)
        return mod1, mod2, mod3, cross_k, cross_v


class SelfAttentionQKV(nn.Module):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.rope = RoPE()

    def forward(self, normed: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv_shape = (1, self.window, self.heads, self.head_dim)
        q_normed = self.norm_q(reshape(self.to_q(normed), qkv_shape))
        k_normed = self.norm_k(reshape(self.to_k(normed), qkv_shape))
        v = transpose(reshape(self.to_v(normed), qkv_shape), (0, 2, 1, 3))
        q = mul(transpose(self.rope(q_normed, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(self.rope(k_normed, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class AnimaSelfWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.dim = config.hidden_size
        self.norm = nn.LayerNorm(self.dim, eps=1e-6, elementwise_affine=False)
        self.attn1 = SelfAttentionQKV(config, window, bits)

    def forward(self, hidden: Tensor, mod1: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = slice_tensor(mod1, -1, 0, d)
        scale = slice_tensor(mod1, -1, d, 2 * d)
        normed = add(mul(self.norm(hidden), add(scale, 1.0)), shift)
        return self.attn1(normed, cos, sin)


class SelfAttentionOut(nn.Module):
    def __init__(self, hidden_size: int, window: int, bits: int, stream_scale: float) -> None:
        self.hidden_size = hidden_size
        self.window = window
        self.to_out = nn.Linear(hidden_size, hidden_size, bits=bits, bias=False)
        self._configure_bindings(stream_scale)

    def _configure_bindings(self, stream_scale: float) -> None:
        self.set_checkpoint_bindings(
            {"to_out.weight": CheckpointBinding("to_out.0.weight", scale_transforms(stream_scale))}
        )

    def forward(self, self_ctx: Tensor) -> Tensor:
        flat = reshape(transpose(self_ctx, (0, 2, 1, 3)), (1, self.window, self.hidden_size))
        return self.to_out(flat)


class CrossAttentionQueryOut(nn.Module):
    def __init__(self, config: TransformerConfig, window: int, bits: int, stream_scale: float) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.Linear(d, d, bits=bits, bias=False)
        self._configure_bindings(stream_scale)

    def _configure_bindings(self, stream_scale: float) -> None:
        self.set_checkpoint_bindings(
            {"to_out.weight": CheckpointBinding("to_out.0.weight", scale_transforms(stream_scale))}
        )

    def forward(self, normed: Tensor, cross_k: Tensor, cross_v: Tensor) -> Tensor:
        d, h, hd, w = self.heads * self.head_dim, self.heads, self.head_dim, self.window
        q_normed = self.norm_q(reshape(self.to_q(normed), (1, w, h, hd)))
        q = mul(transpose(q_normed, (0, 2, 1, 3)), hd**-0.5)
        probs = softmax(matmul(q, cross_k, precision=HMFP(8, 8)), dim=-1)
        cross_ctx = matmul(probs, cross_v, precision=HMFP(8, 8))
        flat = reshape(transpose(cross_ctx, (0, 2, 1, 3)), (1, w, d))
        return self.to_out(flat)


class AnimaWindowPostCrossFFN(nn.Model):
    """Windowed self-attention output projection + in-window cross-attention + FFN."""

    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
        stream_scale: float,
    ) -> None:
        d = config.hidden_size
        self.dim = d
        self.attn1 = SelfAttentionOut(d, window, attention_bits, stream_scale)
        self.attn2 = CrossAttentionQueryOut(config, window, attention_bits, stream_scale)
        self.ff = CosmosFFN(config, ffn_bits, stream_scale)
        self.norm2 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)

    def forward(
        self,
        hidden: Tensor,
        self_ctx: Tensor,
        mod1: Tensor,
        mod2: Tensor,
        mod3: Tensor,
        cross_k: Tensor,
        cross_v: Tensor,
    ) -> Tensor:
        d = self.dim
        gate1 = slice_tensor(mod1, -1, 2 * d, 3 * d)
        hidden = add(hidden, mul(gate1, self.attn1(self_ctx)))

        shift2 = slice_tensor(mod2, -1, 0, d)
        scale2 = slice_tensor(mod2, -1, d, 2 * d)
        gate2 = slice_tensor(mod2, -1, 2 * d, 3 * d)
        norm2 = add(mul(self.norm2(hidden), add(scale2, 1.0)), shift2)
        hidden = add(hidden, mul(gate2, self.attn2(norm2, cross_k, cross_v)))

        shift3 = slice_tensor(mod3, -1, 0, d)
        scale3 = slice_tensor(mod3, -1, d, 2 * d)
        gate3 = slice_tensor(mod3, -1, 2 * d, 3 * d)
        norm3 = add(mul(self.norm3(hidden), add(scale3, 1.0)), shift3)
        return add(hidden, mul(gate3, self.ff(norm3)))


class AnimaOutputMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.linear_1 = nn.Linear(config.hidden_size, config.adaln_lora_dim, bits=bits, bias=False)
        self.linear_2 = nn.Linear(config.adaln_lora_dim, config.hidden_size * 2, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "linear_1.weight": CheckpointBinding("core.norm_out.linear_1.weight"),
                "linear_2.weight": CheckpointBinding("core.norm_out.linear_2.weight"),
            }
        )

    def forward(self, embedded_t: Tensor, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        mod = add(self.linear_2(self.linear_1(silu(embedded_t))), slice_tensor(temb, -1, 0, 2 * d))
        return slice_tensor(mod, -1, 0, d), slice_tensor(mod, -1, d, 2 * d)


class AnimaWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6, elementwise_affine=False)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_out_dim, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings({"proj_out.weight": CheckpointBinding("core.proj_out.weight")})

    def forward(self, hidden: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        normed = self.norm(hidden)
        return self.proj_out(add(mul(normed, add(scale, 1.0)), shift))


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    image_tokens: tir.TensorHandle,
    encoder_hidden_states: tir.TensorHandle,
    timesteps_proj: tir.TensorHandle,
    image_position_ids: tir.TensorHandle,
    image_attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    output_spec: tir.TensorSpec,
    image_token_capacity: int,
    max_position_size: tuple[int, int],
    context_length: int,
    window: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
    stream_scale: float,
) -> tir.TensorHandle:
    """Register stages and wire the active-prefix windowed Anima DiT schedule."""
    max_pos_h, max_pos_w = max_position_size
    max_position_h = max(1, max_pos_h // 16)
    max_position_w = max(1, max_pos_w // 16)
    width = config.hidden_size
    heads = config.num_attention_heads
    head_dim = config.attention_head_dim
    window_count = image_token_capacity // window

    embedded_t, temb = graph.call(builder.stage(AnimaTimePrep(config, bits)), timesteps_proj, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, image_token_capacity, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, image_token_capacity, 1, head_dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        AnimaRopeStage(
            config,
            total_tokens=image_token_capacity,
            max_position_t=1,
            max_position_h=max_position_h,
            max_position_w=max_position_w,
        )
    )
    graph.call(
        rope_stage,
        image_position_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=0),
        ),
    )

    entry_stage = builder.stage(AnimaImageWindowEntry(config, bits=bits, stream_scale=stream_scale))
    graph.call(
        entry_stage,
        image_tokens,
        outputs=(graph.view(state, (1, image_token_capacity, width), axis=1, offset=0),),
    )

    qkv_shape = (1, heads, image_token_capacity, head_dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=image_token_capacity)
    attention = builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        setup_stage = builder.stage(
            AnimaLayerSetup(config, context_length, bits=bits, attention_bits=attention_bits),
            prefix="core.transformer_blocks",
            indices=indices,
        )
        qkv_stage = builder.stage(
            AnimaSelfWindowQKV(config, window, attention_bits), prefix="core.transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            AnimaWindowPostCrossFFN(
                config, window, attention_bits=attention_bits, ffn_bits=ffn_bits, stream_scale=stream_scale
            ),
            prefix="core.transformer_blocks",
            indices=indices,
        )
        mod1, mod2, mod3, cross_k, cross_v = graph.call(
            setup_stage, encoder_hidden_states, embedded_t, temb, outputs=5, layer=layer
        )
        with graph.loop(active_tokens, capacity=window_count, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                mod1,
                graph.view(cos_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, window, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            image_attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=window_count, tile=window) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, window, head_dim), axis=2, index=w_idx),
                mod1,
                mod2,
                mod3,
                cross_k,
                cross_v,
                outputs=(graph.view(target, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_shift, out_scale = graph.call(builder.stage(AnimaOutputMod(config, bits)), embedded_t, temb, outputs=2)
    out_buf = graph.buffer(output_spec, name="output_sample")
    out_stage = builder.stage(AnimaWindowOutput(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=window_count, tile=window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, window, width), axis=1, index=w_idx),
                out_shift,
                out_scale,
                outputs=(graph.view(out_buf, (1, window, config.patch_out_dim), axis=1, index=w_idx),),
                layer=layer,
            )

    return out_buf
