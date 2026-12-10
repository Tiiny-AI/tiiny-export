"""MOSS Image DiT configuration, RoPE axis tables, windowed blocks, and graph schedule."""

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
    mul,
    nn,
    reshape,
    sigmoid,
    silu,
    slice_tensor,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


UNCOND_SKIP_LAYER = 22


@dataclass(frozen=True)
class TransformerConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        return cls(**{name: config[name] for name in cls.__dataclass_fields__ if name in config})

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @property
    def num_bands(self) -> int:
        return self.head_dim // 8

    def __post_init__(self) -> None:
        if min(self.dim, self.ffn_dim, self.num_heads, self.num_layers, self.latent_channels) <= 0:
            raise ValueError("MOSS Image transformer dimensions must be positive")
        if self.dim % self.num_heads or self.head_dim % 64:
            raise ValueError("head_dim must be a positive multiple of 64")


@dataclass(frozen=True)
class MOSSRopeAxisTable:
    axis: int
    max_text: int
    max_h: int
    max_w: int
    num_bands: int
    base: float
    sine: bool

    def _coords(self) -> torch.Tensor:
        if self.axis == 0:
            return torch.zeros(1, dtype=torch.float32)
        if self.axis == 1:
            return torch.arange(self.max_text + 1, dtype=torch.float32)
        if self.axis == 2:
            return (torch.arange(2 * self.max_h - 1, dtype=torch.float32) - (self.max_h - 1)) / 2.0
        if self.axis == 3:
            return (torch.arange(2 * self.max_w - 1, dtype=torch.float32) - (self.max_w - 1)) / 2.0
        raise ValueError(f"invalid MOSS RoPE axis: {self.axis}")

    def build(self) -> np.ndarray:
        exponent = torch.arange(self.num_bands, dtype=torch.float32) / self.num_bands
        bands = 1.0 / (self.base**exponent)
        phase = self._coords()[:, None] * bands[None, :]
        values = phase.sin() if self.sine else phase.cos()
        return values.to(torch.float16).numpy()


def situ(hidden: Tensor, gate: Tensor) -> Tensor:
    gate_act = mul(mul(tanh(mul(gate, 0.25)), 4.0), sigmoid(gate))
    hidden_act = mul(tanh(mul(hidden, 0.04)), 25.0)
    return mul(gate_act, hidden_act)


class MOSSTimeMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.time_in = nn.Linear(config.freq_dim, config.dim, bits=bits, bias=True)
        self.time_out = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.shared_block_modulation = nn.Linear(config.dim, 6 * config.dim, bits=bits, bias=True)
        self.video_head_modulation = nn.Linear(config.dim, 2 * config.dim, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_embedding.0.weight"),
                "time_in.bias": CheckpointBinding("time_embedding.0.bias"),
                "time_out.weight": CheckpointBinding("time_embedding.2.weight"),
                "time_out.bias": CheckpointBinding("time_embedding.2.bias"),
            }
        )

    def forward(self, time_features: Tensor) -> tuple[Tensor, Tensor]:
        time = self.time_out(silu(self.time_in(time_features)))
        modulation = reshape(self.shared_block_modulation(time), (1, 6, self.dim))
        head = reshape(self.video_head_modulation(time), (1, 2, self.dim))
        return modulation, head


class MOSSRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        max_text: int,
        max_h: int,
        max_w: int,
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.head_dim

        def _axis_table(axis: int, length: int, *, sine: bool) -> DerivedConstant:
            kind = "sin" if sine else "cos"
            return DerivedConstant(
                f"transformer.rope.{kind}_{axis}",
                (length, config.num_bands),
                "float16",
                MOSSRopeAxisTable(axis, max_text, max_h, max_w, config.num_bands, config.rope_base, sine),
            )

        self.rope_cos_0 = _axis_table(0, 1, sine=False)
        self.rope_cos_1 = _axis_table(1, max_text + 1, sine=False)
        self.rope_cos_2 = _axis_table(2, 2 * max_h - 1, sine=False)
        self.rope_cos_3 = _axis_table(3, 2 * max_w - 1, sine=False)
        self.rope_sin_0 = _axis_table(0, 1, sine=True)
        self.rope_sin_1 = _axis_table(1, max_text + 1, sine=True)
        self.rope_sin_2 = _axis_table(2, 2 * max_h - 1, sine=True)
        self.rope_sin_3 = _axis_table(3, 2 * max_w - 1, sine=True)

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        idx0 = reshape(slice_tensor(position_ids, -1, 0, 1), (self.total_tokens,))
        idx1 = reshape(slice_tensor(position_ids, -1, 1, 2), (self.total_tokens,))
        idx2 = reshape(slice_tensor(position_ids, -1, 2, 3), (self.total_tokens,))
        idx3 = reshape(slice_tensor(position_ids, -1, 3, 4), (self.total_tokens,))
        cos_half = concat(
            (
                gather(self.rope_cos_0.value(), idx0, dim=0),
                gather(self.rope_cos_1.value(), idx1, dim=0),
                gather(self.rope_cos_2.value(), idx2, dim=0),
                gather(self.rope_cos_3.value(), idx3, dim=0),
            ),
            dim=-1,
        )
        sin_half = concat(
            (
                gather(self.rope_sin_0.value(), idx0, dim=0),
                gather(self.rope_sin_1.value(), idx1, dim=0),
                gather(self.rope_sin_2.value(), idx2, dim=0),
                gather(self.rope_sin_3.value(), idx3, dim=0),
            ),
            dim=-1,
        )
        cos = reshape(concat((cos_half, cos_half), dim=-1), (1, self.total_tokens, 1, self.head_dim))
        sin = reshape(concat((sin_half, sin_half), dim=-1), (1, self.total_tokens, 1, self.head_dim))
        return cos, sin


class MOSSWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.video_embedder = nn.Linear(config.latent_channels, config.dim, bits=bits, bias=True)

    def forward(self, image_latents: Tensor, text_tokens: Tensor, image_mask: Tensor) -> Tensor:
        img_tokens = self.video_embedder(image_latents)
        return add(mul(img_tokens, image_mask), text_tokens)


class MOSSWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_heads
        self.head_dim = config.head_dim
        self.norm1 = nn.RMSNorm(config.dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.rope = RoPE()
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "q.weight": CheckpointBinding("proj.q.weight"),
                "k.weight": CheckpointBinding("proj.k.weight"),
                "v.weight": CheckpointBinding("proj.v.weight"),
            }
        )

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor, modulation: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shift_a = slice_tensor(modulation, 1, 0, 1)
        scale_a = slice_tensor(modulation, 1, 1, 2)
        y = add(mul(self.norm1(hidden), add(scale_a, 1.0)), shift_a)
        head_shape = (1, self.window, self.heads, self.head_dim)
        q = self.q_norm(reshape(self.q(y), head_shape))
        k = self.k_norm(reshape(self.k(y), head_shape))
        v = transpose(reshape(self.v(y), head_shape), (0, 2, 1, 3))
        q_rot = transpose(self.rope(q, cos, sin), (0, 2, 1, 3))
        q = mul(q_rot, self.head_dim**-0.5)
        k = transpose(self.rope(k, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class MOSSWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.ffn_dim = config.ffn_dim
        self.o = nn.Linear(config.dim, config.dim, bits=attention_bits, bias=False)
        self.norm2 = nn.RMSNorm(config.dim, eps=1e-6)
        self.ffn_up = nn.Linear(config.dim, config.ffn_dim, bits=ffn_bits, bias=False)
        self.ffn_gate = nn.Linear(config.dim, config.ffn_dim, bits=ffn_bits, bias=False)
        self.ffn_down = nn.Linear(config.ffn_dim, config.dim, bits=ffn_bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        ffn_dim = self.ffn_dim
        self.set_checkpoint_bindings(
            {
                "o.weight": CheckpointBinding("proj.o.weight"),
                "ffn_up.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight", (TensorTransform.narrow(axis=0, start=0, length=ffn_dim),)
                ),
                "ffn_gate.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight",
                    (TensorTransform.narrow(axis=0, start=ffn_dim, length=ffn_dim),),
                ),
                "ffn_down.weight": CheckpointBinding("proj.ffn_down.weight"),
            }
        )

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor) -> Tensor:
        gate_a = slice_tensor(modulation, 1, 2, 3)
        shift_f = slice_tensor(modulation, 1, 3, 4)
        scale_f = slice_tensor(modulation, 1, 4, 5)
        gate_f = slice_tensor(modulation, 1, 5, 6)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.dim))
        hidden = add(hidden, mul(self.o(merged), gate_a))
        y = add(mul(self.norm2(hidden), add(scale_f, 1.0)), shift_f)
        ffn_out = self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))
        return add(hidden, mul(ffn_out, gate_f))


class MOSSWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.final_norm_video = nn.RMSNorm(config.dim, eps=1e-6)
        self.final_linear_video = nn.Linear(config.dim, config.latent_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, head: Tensor) -> Tensor:
        shift = slice_tensor(head, 1, 0, 1)
        scale = slice_tensor(head, 1, 1, 2)
        normed = add(mul(self.final_norm_video(hidden), add(scale, 1.0)), shift)
        return self.final_linear_video(normed)


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    image_latents: tir.TensorHandle,
    text_tokens: tir.TensorHandle,
    image_mask: tir.TensorHandle,
    position_ids: tir.TensorHandle,
    time_features: tir.TensorHandle,
    joint_attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    velocity_spec: tir.TensorSpec,
    joint_length: int,
    max_text_length: int,
    rope_extent: tuple[int, int],
    layer_indices: tuple[int, ...],
    bits: int,
    attention_bits: int,
    ffn_bits: int,
) -> tir.TensorHandle:
    """Wire the active-prefix windowed DiT schedule over explicit workspace buffers."""
    qw = gcd(joint_length, 512)
    pw = gcd(joint_length, 512)
    width, heads, dim = config.dim, config.num_heads, config.head_dim

    modulation, head = graph.call(builder.stage(MOSSTimeMod(config, bits)), time_features, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, joint_length, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, joint_length, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, joint_length, 1, dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, joint_length, 1, dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        MOSSRopeStage(
            config,
            total_tokens=joint_length,
            max_text=max_text_length,
            max_h=rope_extent[0],
            max_w=rope_extent[1],
        )
    )
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, joint_length, 1, dim), axis=1, offset=0),
            graph.view(sin_buf, (1, joint_length, 1, dim), axis=1, offset=0),
        ),
    )

    entry_stage = builder.stage(MOSSWindowEntry(config, window=pw, bits=bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                entry_stage,
                graph.view(image_latents, (1, pw, config.latent_channels), axis=1, index=window),
                graph.view(text_tokens, (1, pw, width), axis=1, index=window),
                graph.view(image_mask, (1, pw, 1), axis=1, index=window),
                outputs=(graph.view(state, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    qkv_shape = (1, heads, joint_length, dim)
    qkv = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, dim, capacity=joint_length)
    attention = builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)

    def emit_layer(source: Any, target: Any, local_indices: Sequence[int], layer: Any) -> None:
        mapped = tuple(layer_indices[i] for i in local_indices)
        qkv_stage = builder.stage(MOSSWindowQKV(config, qw, attention_bits), prefix="layers", indices=mapped)
        post_stage = builder.stage(
            MOSSWindowPost(config, pw, attention_bits=attention_bits, ffn_bits=ffn_bits),
            prefix="layers",
            indices=mapped,
        )
        with graph.loop(active_tokens, capacity=joint_length // qw, tile=qw) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=window),
                graph.view(cos_buf, (1, qw, 1, dim), axis=1, index=window),
                graph.view(sin_buf, (1, qw, 1, dim), axis=1, index=window),
                modulation,
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            joint_attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                modulation,
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, len(layer_indices)), state, residual, emit_layer)

    velocity_buf = graph.buffer(velocity_spec, name="velocity_tokens")
    out_stage = builder.stage(MOSSWindowOutput(config, pw, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                out_stage,
                graph.view(hidden, (1, pw, width), axis=1, index=window),
                head,
                outputs=(graph.view(velocity_buf, (1, pw, config.latent_channels), axis=1, index=window),),
                layer=layer,
            )

    return velocity_buf
