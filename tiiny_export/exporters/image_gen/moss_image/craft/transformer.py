"""MOSS Image DiT velocity graph (42-layer conditional and 41-layer skip-22 unconditional)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    MaskedAdd,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    gather,
    matmul,
    mul,
    nn,
    reshape,
    sigmoid,
    silu,
    softmax,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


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
    def from_dict(cls, config: dict) -> TransformerConfig:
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


def _situ(hidden: Tensor, gate: Tensor) -> Tensor:
    gate_act = mul(mul(tanh(mul(gate, 0.25)), 4.0), sigmoid(gate))
    hidden_act = mul(tanh(mul(hidden, 0.04)), 25.0)
    return mul(gate_act, hidden_act)


class TransformerEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        joint_length: int,
        max_text: int,
        max_h: int,
        max_w: int,
        bits: int,
    ) -> None:
        self.joint_length = joint_length
        self.dim = config.dim
        self.head_dim = config.head_dim

        axis_lengths = (1, max_text + 1, 2 * max_h - 1, 2 * max_w - 1)
        for axis, length in enumerate(axis_lengths):
            setattr(
                self,
                f"rope_cos_{axis}",
                DerivedConstant(
                    f"transformer.rope.cos_{axis}",
                    (length, config.num_bands),
                    "float16",
                    MOSSRopeAxisTable(axis, max_text, max_h, max_w, config.num_bands, config.rope_base, False),
                ),
            )
            setattr(
                self,
                f"rope_sin_{axis}",
                DerivedConstant(
                    f"transformer.rope.sin_{axis}",
                    (length, config.num_bands),
                    "float16",
                    MOSSRopeAxisTable(axis, max_text, max_h, max_w, config.num_bands, config.rope_base, True),
                ),
            )

        self.video_embedder = nn.Linear(config.latent_channels, config.dim, bits=bits, bias=True)
        self.time_in = nn.Linear(config.freq_dim, config.dim, bits=bits, bias=True)
        self.time_out = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.shared_block_modulation = nn.Linear(config.dim, 6 * config.dim, bits=bits, bias=True)
        self.video_head_modulation = nn.Linear(config.dim, 2 * config.dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_embedding.0.weight"),
                "time_in.bias": CheckpointBinding("time_embedding.0.bias"),
                "time_out.weight": CheckpointBinding("time_embedding.2.weight"),
                "time_out.bias": CheckpointBinding("time_embedding.2.bias"),
            }
        )

    def forward(
        self,
        image_latents: Tensor,
        text_tokens: Tensor,
        image_mask: Tensor,
        position_ids: Tensor,
        time_features: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        img_tokens = self.video_embedder(image_latents)
        joint = add(mul(img_tokens, image_mask), text_tokens)

        idx0 = reshape(Slice(-1, 0, 1)(position_ids), (self.joint_length,))
        idx1 = reshape(Slice(-1, 1, 2)(position_ids), (self.joint_length,))
        idx2 = reshape(Slice(-1, 2, 3)(position_ids), (self.joint_length,))
        idx3 = reshape(Slice(-1, 3, 4)(position_ids), (self.joint_length,))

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
        cos = reshape(concat((cos_half, cos_half), dim=-1), (1, self.joint_length, 1, self.head_dim))
        sin = reshape(concat((sin_half, sin_half), dim=-1), (1, self.joint_length, 1, self.head_dim))

        time = self.time_out(silu(self.time_in(time_features)))
        modulation = reshape(self.shared_block_modulation(time), (1, 6, self.dim))
        head = reshape(self.video_head_modulation(time), (1, 2, self.dim))
        return joint, modulation, head, cos, sin


class MOSSBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        seq_len: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.heads = config.num_heads
        self.head_dim = config.head_dim
        self.dim = config.dim
        attn_bits = bits if attention_bits is None else attention_bits
        mlp_bits = bits if ffn_bits is None else ffn_bits

        self.norm1 = nn.RMSNorm(config.dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(config.dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q = nn.Linear(config.dim, config.dim, bits=attn_bits, bias=False)
        self.k = nn.Linear(config.dim, config.dim, bits=attn_bits, bias=False)
        self.v = nn.Linear(config.dim, config.dim, bits=attn_bits, bias=False)
        self.o = nn.Linear(config.dim, config.dim, bits=attn_bits, bias=False)
        self.ffn_up = nn.Linear(config.dim, config.ffn_dim, bits=mlp_bits, bias=False)
        self.ffn_gate = nn.Linear(config.dim, config.ffn_dim, bits=mlp_bits, bias=False)
        self.ffn_down = nn.Linear(config.ffn_dim, config.dim, bits=mlp_bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "q.weight": CheckpointBinding("proj.q.weight"),
                "k.weight": CheckpointBinding("proj.k.weight"),
                "v.weight": CheckpointBinding("proj.v.weight"),
                "o.weight": CheckpointBinding("proj.o.weight"),
                "ffn_up.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight", (TensorTransform.narrow(axis=0, start=0, length=config.ffn_dim),)
                ),
                "ffn_gate.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight",
                    (TensorTransform.narrow(axis=0, start=config.ffn_dim, length=config.ffn_dim),),
                ),
                "ffn_down.weight": CheckpointBinding("proj.ffn_down.weight"),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        modulation: Tensor,
        mask: Tensor,
    ) -> Tensor:
        shift_a = Slice(1, 0, 1)(modulation)
        scale_a = Slice(1, 1, 2)(modulation)
        gate_a = Slice(1, 2, 3)(modulation)
        shift_f = Slice(1, 3, 4)(modulation)
        scale_f = Slice(1, 4, 5)(modulation)
        gate_f = Slice(1, 5, 6)(modulation)

        y = add(mul(self.norm1(hidden), add(scale_a, 1.0)), shift_a)
        q = self.q_norm(reshape(self.q(y), (1, self.seq_len, self.heads, self.head_dim)))
        k = self.k_norm(reshape(self.k(y), (1, self.seq_len, self.heads, self.head_dim)))
        v = transpose(reshape(self.v(y), (1, self.seq_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 3, 1))
        scores = MaskedAdd()(matmul(q, k, precision=HMFP(8, 8)), mask)
        probs = softmax(scores, dim=-1)
        attended = matmul(probs, v, precision=HMFP(8, 8))
        attn_out = self.o(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.seq_len, self.dim)))
        hidden = add(hidden, mul(attn_out, gate_a))

        y = add(mul(self.norm2(hidden), add(scale_f, 1.0)), shift_f)
        ffn_out = self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))
        return add(hidden, mul(ffn_out, gate_f))


class MOSSOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.final_norm_video = nn.RMSNorm(config.dim, eps=1e-6)
        self.final_linear_video = nn.Linear(config.dim, config.latent_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, head: Tensor) -> Tensor:
        shift = Slice(1, 0, 1)(head)
        scale = Slice(1, 1, 2)(head)
        return self.final_linear_video(add(mul(self.final_norm_video(hidden), add(scale, 1.0)), shift))


def build_transformer(
    config: TransformerConfig,
    *,
    joint_length: int = 2048,
    max_text_length: int = 1024,
    rope_extent: tuple[int, int] = (96, 96),
    skip_layer: int | None = None,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if joint_length <= 0 or joint_length % 64:
        raise ValueError("MOSS Image transformer requires joint_length to be a positive multiple of 64")
    if skip_layer is not None and not 0 <= skip_layer < config.num_layers:
        raise ValueError(f"skip_layer must be in [0, {config.num_layers})")
    layer_indices = tuple(i for i in range(config.num_layers) if i != skip_layer)
    component_name = "transformer" if skip_layer is None else "transformer_uncond"
    suffix = "" if skip_layer is None else f"_skip{skip_layer}"

    builder = GraphBuilder(bits)
    entry = builder.stage(
        TransformerEntry(
            config,
            joint_length=joint_length,
            max_text=max_text_length,
            max_h=rope_extent[0],
            max_w=rope_extent[1],
            bits=bits,
        )
    )
    blocks = builder.stage(
        MOSSBlock(config, joint_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        "layers",
        indices=layer_indices,
    )
    output = builder.stage(MOSSOutput(config, bits))

    inputs = {
        "image_latents": tir.TensorSpec((1, joint_length, config.latent_channels)),
        "text_tokens": tir.TensorSpec((1, joint_length, config.dim)),
        "image_mask": tir.TensorSpec((1, joint_length, 1)),
        "position_ids": tir.TensorSpec((joint_length, 4), "int32"),
        "time_features": tir.TensorSpec((1, config.freq_dim)),
        "joint_attention_mask": tir.TensorSpec((1, 1, 1, joint_length)),
    }
    graph = tir.GraphBuilder(inputs)
    image_latents, text_tokens, image_mask, position_ids, time_features, joint_attention_mask = graph.inputs
    hidden, modulation, head, cos, sin = graph.call(
        entry, image_latents, text_tokens, image_mask, position_ids, time_features, outputs=5
    )
    with graph.loop(len(layer_indices)):
        hidden = graph.call(blocks, hidden, cos, sin, modulation, joint_attention_mask, outputs=(hidden,))
    velocity_tokens = graph.call(output, hidden, head, outputs=1)
    program = graph.build({"velocity_tokens": velocity_tokens})

    return builder.finish(
        f"transformer_joint_{joint_length}{suffix}",
        component_name,
        program,
        inputs,
        {"velocity_tokens": tir.TensorSpec((1, joint_length, config.latent_channels))},
    )
