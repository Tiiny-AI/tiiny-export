"""ERNIE Image single-stream shared-AdaLN transformer denoiser."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    LayerNorm,
    MaskedAdd,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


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
    def from_dict(cls, config: dict) -> TransformerConfig:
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


class TransformerEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        axis_lengths: tuple[int, int, int],
        bits: int,
    ) -> None:
        self.total_tokens = total_tokens
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        for axis, (length, dim) in enumerate(zip(axis_lengths, config.rope_axes_dim, strict=True)):
            setattr(
                self,
                f"rope_cos_{axis}",
                DerivedConstant(
                    f"transformer.rope.cos_{axis}",
                    (length, dim),
                    "float16",
                    ErnieRopeAxisTable(length, dim, config.rope_theta, False),
                ),
            )
            setattr(
                self,
                f"rope_sin_{axis}",
                DerivedConstant(
                    f"transformer.rope.sin_{axis}",
                    (length, dim),
                    "float16",
                    ErnieRopeAxisTable(length, dim, config.rope_theta, True),
                ),
            )

        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=True)
        self.text_proj = (
            nn.Linear(config.text_in_dim, config.hidden_size, bits=bits, bias=False)
            if config.text_in_dim != config.hidden_size
            else None
        )
        self.time_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.time_linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.adaln_mod = nn.Linear(config.hidden_size, config.hidden_size * 6, bits=bits, bias=True)

        bindings: dict[str, CheckpointBinding] = {
            "x_embedder.weight": CheckpointBinding(
                "x_embedder.proj.weight", (TensorTransform("reshape", (config.hidden_size, config.in_channels)),)
            ),
            "x_embedder.bias": CheckpointBinding("x_embedder.proj.bias"),
            "time_linear_1.weight": CheckpointBinding("time_embedding.linear_1.weight"),
            "time_linear_1.bias": CheckpointBinding("time_embedding.linear_1.bias"),
            "time_linear_2.weight": CheckpointBinding("time_embedding.linear_2.weight"),
            "time_linear_2.bias": CheckpointBinding("time_embedding.linear_2.bias"),
            "adaln_mod.weight": CheckpointBinding("adaLN_modulation.1.weight"),
            "adaln_mod.bias": CheckpointBinding("adaLN_modulation.1.bias"),
        }
        if self.text_proj is not None:
            bindings["text_proj.weight"] = CheckpointBinding("text_proj.weight")
        self.set_checkpoint_bindings(bindings)

    def forward(
        self,
        image_tokens: Tensor,
        text_bth: Tensor,
        time_proj: Tensor,
        position_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        img = self.x_embedder(image_tokens)
        txt = text_bth if self.text_proj is None else self.text_proj(text_bth)
        hidden = concat((img, txt), dim=1)

        cond = self.time_linear_2(silu(self.time_linear_1(time_proj)))
        mod = reshape(self.adaln_mod(silu(cond)), (1, 1, self.hidden_size * 6))

        pos_flat = reshape(position_ids, (self.total_tokens, 3))
        idx0 = reshape(Slice(-1, 0, 1)(pos_flat), (self.total_tokens,))
        idx1 = reshape(Slice(-1, 1, 2)(pos_flat), (self.total_tokens,))
        idx2 = reshape(Slice(-1, 2, 3)(pos_flat), (self.total_tokens,))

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
        return hidden, cond, mod, cos, sin


class ErnieAttention(nn.Module):
    def __init__(self, config: TransformerConfig, seq_len: int, bits: int) -> None:
        self.seq_len = seq_len
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None
        self.to_out = nn.Linear(d, d, bits=bits, bias=False)
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        q = reshape(self.to_q(hidden), (1, self.seq_len, self.heads, self.head_dim))
        k = reshape(self.to_k(hidden), (1, self.seq_len, self.heads, self.head_dim))
        v = transpose(reshape(self.to_v(hidden), (1, self.seq_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 3, 1))
        scores = MaskedAdd()(matmul(q, k, precision=HMFP(8, 8)), mask)
        probs = softmax(scores, dim=-1)
        attended = matmul(probs, v, precision=HMFP(8, 8))
        return self.to_out(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.seq_len, self.heads * self.head_dim)))


class ErnieFeedForward(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bits=bits, bias=False)
        self.linear_fc2 = nn.Linear(config.ffn_hidden_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_fc2(mul(self.up_proj(hidden), gelu(self.gate_proj(hidden), approximate=False)))


class ErnieSharedAdaLNBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        seq_len: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.hidden_size = config.hidden_size
        attn_bits = bits if attention_bits is None else attention_bits
        mlp_bits = bits if ffn_bits is None else ffn_bits
        self.adaLN_sa_ln = nn.RMSNorm(config.hidden_size, eps=config.eps)
        self.self_attention = ErnieAttention(config, seq_len, attn_bits)
        self.adaLN_mlp_ln = nn.RMSNorm(config.hidden_size, eps=config.eps)
        self.mlp = ErnieFeedForward(config, mlp_bits)

    def forward(
        self,
        hidden: Tensor,
        mod: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor,
    ) -> Tensor:
        d = self.hidden_size
        shift_msa = Slice(-1, 0, d)(mod)
        scale_msa = Slice(-1, d, 2 * d)(mod)
        gate_msa = Slice(-1, 2 * d, 3 * d)(mod)
        shift_mlp = Slice(-1, 3 * d, 4 * d)(mod)
        scale_mlp = Slice(-1, 4 * d, 5 * d)(mod)
        gate_mlp = Slice(-1, 5 * d, 6 * d)(mod)

        sa_in = add(mul(self.adaLN_sa_ln(hidden), add(scale_msa, 1.0)), shift_msa)
        hidden = add(hidden, mul(gate_msa, self.self_attention(sa_in, cos, sin, mask)))
        mlp_in = add(mul(self.adaLN_mlp_ln(hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(hidden, mul(gate_mlp, self.mlp(mlp_in)))


class ErnieOutput(nn.Model):
    def __init__(self, config: TransformerConfig, image_tokens: int, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.image_tokens = image_tokens
        self.eps = config.eps
        self.final_norm_linear = nn.Linear(config.hidden_size, config.hidden_size * 2, bits=bits, bias=True)
        self.final_linear = nn.Linear(config.hidden_size, config.out_channels, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "final_norm_linear.weight": CheckpointBinding("final_norm.linear.weight"),
                "final_norm_linear.bias": CheckpointBinding("final_norm.linear.bias"),
                "final_linear.weight": CheckpointBinding("final_linear.weight"),
                "final_linear.bias": CheckpointBinding("final_linear.bias"),
            }
        )

    def forward(self, hidden: Tensor, cond: Tensor) -> Tensor:
        d = self.hidden_size
        img = Slice(1, 0, self.image_tokens)(hidden)
        mod = reshape(self.final_norm_linear(cond), (1, 1, 2 * d))
        scale = Slice(-1, 0, d)(mod)
        shift = Slice(-1, d, 2 * d)(mod)
        normed = LayerNorm(d, eps=self.eps, force_fp32=True)(img)
        return self.final_linear(add(mul(normed, add(scale, 1.0)), shift))


def build_transformer(
    config: TransformerConfig,
    *,
    image_size: tuple[int, int] = (512, 512),
    max_position_size: tuple[int, int] | None = None,
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    height, width = image_size
    if min(height, width) <= 0 or height % 16 or width % 16 or context_length <= 0 or context_length % 64:
        raise ValueError("ERNIE Image transformer requires 16-aligned image size and 64-aligned context_length")
    max_pos_h, max_pos_w = image_size if max_position_size is None else max_position_size
    latent_h = height // 16
    latent_w = width // 16
    image_tokens = latent_h * latent_w
    total_tokens = image_tokens + context_length
    axis_lengths = (
        context_length + 1,
        max(max_pos_h // 16, latent_h),
        max(max_pos_w // 16, latent_w),
    )

    builder = GraphBuilder(bits)
    entry = builder.stage(TransformerEntry(config, total_tokens=total_tokens, axis_lengths=axis_lengths, bits=bits))
    blocks = builder.stage(
        ErnieSharedAdaLNBlock(
            config,
            total_tokens,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "layers",
        indices=range(config.num_layers),
    )
    output = builder.stage(ErnieOutput(config, image_tokens, bits))

    inputs = {
        "image_tokens": tir.TensorSpec((1, image_tokens, config.in_channels)),
        "text_bth": tir.TensorSpec((1, context_length, config.text_in_dim)),
        "time_proj": tir.TensorSpec((1, config.hidden_size)),
        "position_ids": tir.TensorSpec((1, total_tokens, 3), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
    }
    graph = tir.GraphBuilder(inputs)
    image_tokens_in, text_bth, time_proj, position_ids, attention_mask = graph.inputs
    hidden, cond, mod, cos, sin = graph.call(entry, image_tokens_in, text_bth, time_proj, position_ids, outputs=5)
    with graph.loop(config.num_layers):
        hidden = graph.call(blocks, hidden, mod, cos, sin, attention_mask, outputs=(hidden,))
    output_sample = graph.call(output, hidden, cond, outputs=1)
    program = graph.build({"output_sample": output_sample})

    return builder.finish(
        f"transformer_{context_length}_{width}x{height}",
        "transformer",
        program,
        inputs,
        {"output_sample": tir.TensorSpec((1, image_tokens, config.out_channels))},
    )
