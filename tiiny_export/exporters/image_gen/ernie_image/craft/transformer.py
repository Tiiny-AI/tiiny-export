"""ERNIE Image DiT configuration, rotary table, windowed blocks, and graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    gather,
    gelu,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


@dataclass(frozen=True)
class TransformerConfig:
    hidden_size: int = 4096
    ffn_hidden_size: int = 12288
    num_attention_heads: int = 32
    num_layers: int = 36
    in_channels: int = 128
    out_channels: int = 128
    patch_size: int = 1
    text_in_dim: int = 3072
    rope_theta: int = 256
    rope_axes_dim: tuple[int, int, int] = (32, 48, 48)
    eps: float = 1e-6
    qk_layernorm: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "rope_axes_dim" in values:
            values["rope_axes_dim"] = tuple(int(v) for v in values["rope_axes_dim"])
        return cls(**values)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.ffn_hidden_size, self.num_attention_heads, self.num_layers) <= 0:
            raise ValueError("transformer dimensions must be positive")
        if self.patch_size != 1:
            raise ValueError("ERNIE Image Craft transformer requires patch_size=1")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 64:
            raise ValueError("head_dim must be a positive multiple of 64")
        if sum(self.rope_axes_dim) != self.head_dim or any(d % 2 for d in self.rope_axes_dim):
            raise ValueError("rope_axes_dim must be even and sum to head_dim")


@dataclass(frozen=True)
class ErnieRopeAxisTable:
    length: int
    dim: int
    theta: int
    sine: bool

    def build(self) -> np.ndarray:
        positions = torch.arange(self.length, dtype=torch.float32)
        scale = torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim
        omega = 1.0 / (self.theta**scale)
        freqs = torch.outer(positions, omega)
        repeated = torch.stack((freqs, freqs), dim=-1).reshape(self.length, self.dim)
        values = repeated.sin() if self.sine else repeated.cos()
        return values.to(torch.float16).numpy()


class ErnieFeedForward(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bits=bits, bias=False)
        self.linear_fc2 = nn.Linear(config.ffn_hidden_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = gelu(self.gate_proj(hidden), approximate=False)
        projected = self.up_proj(hidden)
        return self.linear_fc2(mul(projected, gated))


class ErnieTimeMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.time_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.time_linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.adaln_mod = nn.Linear(config.hidden_size, config.hidden_size * 6, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "time_linear_1.weight": CheckpointBinding("time_embedding.linear_1.weight"),
                "time_linear_1.bias": CheckpointBinding("time_embedding.linear_1.bias"),
                "time_linear_2.weight": CheckpointBinding("time_embedding.linear_2.weight"),
                "time_linear_2.bias": CheckpointBinding("time_embedding.linear_2.bias"),
                "adaln_mod.weight": CheckpointBinding("adaLN_modulation.1.weight"),
                "adaln_mod.bias": CheckpointBinding("adaLN_modulation.1.bias"),
            }
        )

    def forward(self, time_proj: Tensor) -> tuple[Tensor, Tensor]:
        cond = self.time_linear_2(silu(self.time_linear_1(time_proj)))
        mod = reshape(self.adaln_mod(silu(cond)), (1, 1, self.hidden_size * 6))
        return cond, mod


class ErnieRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        axis_lengths: tuple[int, int, int],
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.head_dim
        len0, len1, len2 = axis_lengths
        dim0, dim1, dim2 = config.rope_axes_dim
        self.rope_cos_0 = DerivedConstant(
            "transformer.rope.cos_0",
            (len0, dim0),
            "float16",
            ErnieRopeAxisTable(len0, dim0, config.rope_theta, False),
        )
        self.rope_sin_0 = DerivedConstant(
            "transformer.rope.sin_0",
            (len0, dim0),
            "float16",
            ErnieRopeAxisTable(len0, dim0, config.rope_theta, True),
        )
        self.rope_cos_1 = DerivedConstant(
            "transformer.rope.cos_1",
            (len1, dim1),
            "float16",
            ErnieRopeAxisTable(len1, dim1, config.rope_theta, False),
        )
        self.rope_sin_1 = DerivedConstant(
            "transformer.rope.sin_1",
            (len1, dim1),
            "float16",
            ErnieRopeAxisTable(len1, dim1, config.rope_theta, True),
        )
        self.rope_cos_2 = DerivedConstant(
            "transformer.rope.cos_2",
            (len2, dim2),
            "float16",
            ErnieRopeAxisTable(len2, dim2, config.rope_theta, False),
        )
        self.rope_sin_2 = DerivedConstant(
            "transformer.rope.sin_2",
            (len2, dim2),
            "float16",
            ErnieRopeAxisTable(len2, dim2, config.rope_theta, True),
        )

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        pos_flat = reshape(position_ids, (self.total_tokens, 3))
        idx0 = reshape(slice_tensor(pos_flat, -1, 0, 1), (self.total_tokens,))
        idx1 = reshape(slice_tensor(pos_flat, -1, 1, 2), (self.total_tokens,))
        idx2 = reshape(slice_tensor(pos_flat, -1, 2, 3), (self.total_tokens,))
        cos = reshape(
            concat(
                (
                    gather(self.rope_cos_0.value(), idx0, dim=0),
                    gather(self.rope_cos_1.value(), idx1, dim=0),
                    gather(self.rope_cos_2.value(), idx2, dim=0),
                ),
                dim=-1,
            ),
            (1, self.total_tokens, 1, self.head_dim),
        )
        sin = reshape(
            concat(
                (
                    gather(self.rope_sin_0.value(), idx0, dim=0),
                    gather(self.rope_sin_1.value(), idx1, dim=0),
                    gather(self.rope_sin_2.value(), idx2, dim=0),
                ),
                dim=-1,
            ),
            (1, self.total_tokens, 1, self.head_dim),
        )
        return cos, sin


class ErnieTextEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        context_length: int,
        bits: int,
    ) -> None:
        self.context_length = context_length
        self.text_proj = (
            nn.Linear(config.text_in_dim, config.hidden_size, bits=bits, bias=False)
            if config.text_in_dim != config.hidden_size
            else None
        )
        if self.text_proj is not None:
            self.set_checkpoint_bindings({"text_proj.weight": CheckpointBinding("text_proj.weight")})

    def forward(self, text_bth: Tensor) -> Tensor:
        return text_bth if self.text_proj is None else self.text_proj(text_bth)


class ErnieImageWindowEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        window: int,
        bits: int,
    ) -> None:
        self.window = window
        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=True)
        self._configure_bindings(config)

    def _configure_bindings(self, config: TransformerConfig) -> None:
        self.set_checkpoint_bindings(
            {
                "x_embedder.weight": CheckpointBinding(
                    "x_embedder.proj.weight",
                    (TensorTransform("reshape", (config.hidden_size, config.in_channels)),),
                ),
                "x_embedder.bias": CheckpointBinding("x_embedder.proj.bias"),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return self.x_embedder(image_tokens)


class ErnieWindowQKVAttention(nn.Module):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None
        self.rope = RoPE()

    def forward(self, sa_in: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv_shape = (1, self.window, self.heads, self.head_dim)
        q = reshape(self.to_q(sa_in), qkv_shape)
        k = reshape(self.to_k(sa_in), qkv_shape)
        v = transpose(reshape(self.to_v(sa_in), qkv_shape), (0, 2, 1, 3))
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)
        q = mul(transpose(self.rope(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(self.rope(k, cos, sin), (0, 2, 1, 3))
        return q, k, v


class ErnieWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.hidden_size = config.hidden_size
        self.adaLN_sa_ln = nn.RMSNorm(config.hidden_size, eps=config.eps)
        self.self_attention = ErnieWindowQKVAttention(config, window, bits)

    def forward(self, hidden: Tensor, mod: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.hidden_size
        shift_msa = slice_tensor(mod, -1, 0, d)
        scale_msa = slice_tensor(mod, -1, d, 2 * d)
        sa_in = add(mul(self.adaLN_sa_ln(hidden), add(scale_msa, 1.0)), shift_msa)
        q, k, v = self.self_attention(sa_in, cos, sin)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class ErnieOutAttention(nn.Module):
    def __init__(self, hidden: int, bits: int) -> None:
        self.to_out = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, context: Tensor) -> Tensor:
        return self.to_out(context)


class ErnieWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.hidden_size = config.hidden_size
        d = config.hidden_size
        self.self_attention = ErnieOutAttention(d, attention_bits)
        self.adaLN_mlp_ln = nn.RMSNorm(d, eps=config.eps)
        self.mlp = ErnieFeedForward(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, mod: Tensor) -> Tensor:
        d = self.hidden_size
        gate_msa = slice_tensor(mod, -1, 2 * d, 3 * d)
        shift_mlp = slice_tensor(mod, -1, 3 * d, 4 * d)
        scale_mlp = slice_tensor(mod, -1, 4 * d, 5 * d)
        gate_mlp = slice_tensor(mod, -1, 5 * d, 6 * d)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.self_attention(merged)))
        mlp_in = add(mul(self.adaLN_mlp_ln(hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(hidden, mul(gate_mlp, self.mlp(mlp_in)))


class ErnieOutputMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.final_norm_linear = nn.Linear(config.hidden_size, config.hidden_size * 2, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "final_norm_linear.weight": CheckpointBinding("final_norm.linear.weight"),
                "final_norm_linear.bias": CheckpointBinding("final_norm.linear.bias"),
            }
        )

    def forward(self, cond: Tensor) -> tuple[Tensor, Tensor]:
        d = self.hidden_size
        mod = reshape(self.final_norm_linear(cond), (1, 1, 2 * d))
        return slice_tensor(mod, -1, 0, d), slice_tensor(mod, -1, d, 2 * d)


class ErnieWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.eps, elementwise_affine=False, force_fp32=True)
        self.final_linear = nn.Linear(config.hidden_size, config.out_channels, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "final_linear.weight": CheckpointBinding("final_linear.weight"),
                "final_linear.bias": CheckpointBinding("final_linear.bias"),
            }
        )

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        normed = self.norm(hidden)
        return self.final_linear(add(mul(normed, add(scale, 1.0)), shift))


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    image_tokens: tir.TensorHandle,
    text_bth: tir.TensorHandle,
    time_proj: tir.TensorHandle,
    position_ids: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    output_spec: tir.TensorSpec,
    image_token_capacity: int,
    max_position_size: tuple[int, int],
    context_length: int,
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    qkv_window: int | None = None,
    post_window: int | None = None,
    attention_tiles: tuple[int, int] | None = None,
    head_tile: int | None = None,
) -> tir.TensorHandle:
    """Wire the dynamic-token windowed ERNIE Image DiT schedule over workspace buffers."""
    total_tokens = context_length + image_token_capacity
    qw = gcd(total_tokens, 512) if qkv_window is None else qkv_window
    pw = gcd(total_tokens, 512) if post_window is None else post_window
    if total_tokens % qw or total_tokens % pw:
        raise ValueError(f"total_tokens={total_tokens} must be divisible by qw={qw} and pw={pw}")
    img_window = gcd(image_token_capacity, 512)
    max_pos_h, max_pos_w = max_position_size
    axis_lengths = (context_length + 1, max_pos_h // 16, max_pos_w // 16)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim

    cond, mod = graph.call(builder.stage(ErnieTimeMod(config, bits)), time_proj, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        ErnieRopeStage(config, total_tokens=total_tokens, axis_lengths=axis_lengths)
    )
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, total_tokens, 1, dim), axis=1, offset=0),
            graph.view(sin_buf, (1, total_tokens, 1, dim), axis=1, offset=0),
        ),
    )

    text_entry = builder.stage(ErnieTextEntry(config, context_length=context_length, bits=bits))
    graph.call(
        text_entry,
        text_bth,
        outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),),
    )

    img_entry = builder.stage(ErnieImageWindowEntry(config, window=img_window, bits=bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as window:
            graph.call(
                img_entry,
                graph.view(image_tokens, (1, img_window, config.in_channels), axis=1, index=window),
                outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=window),),
                layer=layer,
            )

    qkv_shape = (1, heads, total_tokens, dim)
    qkv = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    default_tiles, default_head_tile = preferred_static_attention_config(heads, dim, capacity=total_tokens)
    resolved_tiles = default_tiles if attention_tiles is None else attention_tiles
    resolved_head_tile = default_head_tile if head_tile is None else head_tile
    attention = builder.stage(
        StaticAttentionStage(tiles=resolved_tiles, head_tile=resolved_head_tile),
        native_io=True,
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        qkv_stage = builder.stage(ErnieWindowQKV(config, qw, attn_bits), prefix="layers", indices=indices)
        post_stage = builder.stage(
            ErnieWindowPost(config, pw, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="layers",
            indices=indices,
        )
        with graph.loop(active_tokens, capacity=total_tokens // qw, tile=qw) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=window),
                mod,
                graph.view(cos_buf, (1, qw, 1, dim), axis=1, index=window),
                graph.view(sin_buf, (1, qw, 1, dim), axis=1, index=window),
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=total_tokens // pw, tile=pw) as window:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                mod,
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_scale, out_shift = graph.call(builder.stage(ErnieOutputMod(config, bits)), cond, outputs=2)
    output_buf = graph.buffer(output_spec, name="output_sample")
    out_stage = builder.stage(ErnieWindowOutput(config, img_window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as window:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=window),
                out_scale,
                out_shift,
                outputs=(graph.view(output_buf, (1, img_window, config.out_channels), axis=1, index=window),),
                layer=layer,
            )

    return output_buf
