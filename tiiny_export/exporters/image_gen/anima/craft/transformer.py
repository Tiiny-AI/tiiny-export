"""Anima CosmosTransformer3DModel denoiser with residual-stream FP16 scaling."""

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
    QuantizationPolicy,
    RoPE,
    Slice,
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
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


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
    def from_dict(cls, config: dict) -> TransformerConfig:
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


def _scale_transforms(factor: float) -> tuple[TensorTransform, ...]:
    if factor == 1.0:
        return ()
    return (TensorTransform.scale(factor),)


class TransformerEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        image_tokens: int,
        max_position_t: int,
        max_position_h: int,
        max_position_w: int,
        bits: int,
        stream_scale: float,
    ) -> None:
        self.image_tokens = image_tokens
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

        self.t_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.t_linear_2 = nn.Linear(config.hidden_size, config.hidden_size * 3, bits=bits, bias=False)
        self.t_norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        patch_prec = None if config.patch_in_dim % 64 else QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.patch_proj = nn.Linear(config.patch_in_dim, config.hidden_size, precision=patch_prec, bias=False)
        self.set_checkpoint_bindings(
            {
                "t_linear_1.weight": CheckpointBinding("core.time_embed.t_embedder.linear_1.weight"),
                "t_linear_2.weight": CheckpointBinding("core.time_embed.t_embedder.linear_2.weight"),
                "t_norm.weight": CheckpointBinding("core.time_embed.norm.weight"),
                "patch_proj.weight": CheckpointBinding(
                    "core.patch_embed.proj.weight", _scale_transforms(stream_scale)
                ),
            }
        )

    def forward(
        self,
        image_tokens: Tensor,
        timesteps_proj: Tensor,
        image_position_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hidden = self.patch_proj(image_tokens)
        temb = self.t_linear_2(silu(self.t_linear_1(timesteps_proj)))
        embedded_t = self.t_norm(timesteps_proj)

        pos_flat = reshape(image_position_ids, (self.image_tokens, 3))
        idx_t = reshape(Slice(-1, 0, 1)(pos_flat), (self.image_tokens,))
        idx_h = reshape(Slice(-1, 1, 2)(pos_flat), (self.image_tokens,))
        idx_w = reshape(Slice(-1, 2, 3)(pos_flat), (self.image_tokens,))

        t_cos = gather(self.rope_t_cos.value(), idx_t, dim=0)
        h_cos = gather(self.rope_h_cos.value(), idx_h, dim=0)
        w_cos = gather(self.rope_w_cos.value(), idx_w, dim=0)
        t_sin = gather(self.rope_t_sin.value(), idx_t, dim=0)
        h_sin = gather(self.rope_h_sin.value(), idx_h, dim=0)
        w_sin = gather(self.rope_w_sin.value(), idx_w, dim=0)

        cos_cat = concat((t_cos, h_cos, w_cos, t_cos, h_cos, w_cos), dim=-1)
        sin_cat = concat((t_sin, h_sin, w_sin, t_sin, h_sin, w_sin), dim=-1)
        cos = reshape(cos_cat, (1, self.image_tokens, 1, self.head_dim))
        sin = reshape(sin_cat, (1, self.image_tokens, 1, self.head_dim))
        return hidden, embedded_t, temb, cos, sin


class CosmosAdaLNZero(nn.Module):
    def __init__(self, hidden_size: int, lora_dim: int, bits: int) -> None:
        self.hidden_size = hidden_size
        self.linear_1 = nn.Linear(hidden_size, lora_dim, bits=bits, bias=False)
        self.linear_2 = nn.Linear(lora_dim, hidden_size * 3, bits=bits, bias=False)

    def forward(
        self, hidden: Tensor, embedded_t: Tensor, temb: Tensor
    ) -> tuple[Tensor, Tensor]:
        mod = add(self.linear_2(self.linear_1(silu(embedded_t))), temb)
        d = self.hidden_size
        shift = Slice(-1, 0, d)(mod)
        scale = Slice(-1, d, 2 * d)(mod)
        gate = Slice(-1, 2 * d, 3 * d)(mod)
        normed = LayerNorm(d, eps=1e-6, force_fp32=True)(hidden)
        return add(mul(normed, add(scale, 1.0)), shift), gate


class CosmosSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig, seq_len: int, bits: int, stream_scale: float) -> None:
        self.seq_len = seq_len
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.Linear(d, d, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight", _scale_transforms(stream_scale)),
            }
        )

    def forward(
        self, hidden: Tensor, cos: Tensor, sin: Tensor, mask: Tensor
    ) -> Tensor:
        q = self.norm_q(reshape(self.to_q(hidden), (1, self.seq_len, self.heads, self.head_dim)))
        k = self.norm_k(reshape(self.to_k(hidden), (1, self.seq_len, self.heads, self.head_dim)))
        v = transpose(reshape(self.to_v(hidden), (1, self.seq_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 3, 1))
        scores = MaskedAdd()(matmul(q, k, precision=HMFP(8, 8)), mask)
        probs = softmax(scores, dim=-1)
        attended = matmul(probs, v, precision=HMFP(8, 8))
        return self.to_out(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.seq_len, self.heads * self.head_dim)))


class CosmosCrossAttention(nn.Module):
    def __init__(
        self, config: TransformerConfig, image_tokens: int, text_tokens: int, bits: int, stream_scale: float
    ) -> None:
        self.image_tokens = image_tokens
        self.text_tokens = text_tokens
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d = config.hidden_size
        self.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.to_k = nn.Linear(config.text_embed_dim, d, bits=bits, bias=False)
        self.to_v = nn.Linear(config.text_embed_dim, d, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.Linear(d, d, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight", _scale_transforms(stream_scale)),
            }
        )

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        q = self.norm_q(reshape(self.to_q(hidden), (1, self.image_tokens, self.heads, self.head_dim)))
        k = self.norm_k(reshape(self.to_k(context), (1, self.text_tokens, self.heads, self.head_dim)))
        v = transpose(reshape(self.to_v(context), (1, self.text_tokens, self.heads, self.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(q, (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(k, (0, 2, 3, 1))
        probs = softmax(matmul(q, k, precision=HMFP(8, 8)), dim=-1)
        attended = matmul(probs, v, precision=HMFP(8, 8))
        out = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.image_tokens, self.heads * self.head_dim))
        return self.to_out(out)


class CosmosFFN(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int, stream_scale: float) -> None:
        self.proj_in = nn.Linear(config.hidden_size, config.ffn_dim, bits=bits, bias=False)
        self.proj_out = nn.Linear(config.ffn_dim, config.hidden_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "proj_in.weight": CheckpointBinding("net.0.proj.weight"),
                "proj_out.weight": CheckpointBinding("net.2.weight", _scale_transforms(stream_scale)),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.proj_out(gelu(self.proj_in(hidden), approximate=False))


class CosmosBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        image_tokens: int,
        text_tokens: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
        stream_scale: float = DEFAULT_STREAM_SCALE,
    ) -> None:
        attn_bits = bits if attention_bits is None else attention_bits
        mlp_bits = bits if ffn_bits is None else ffn_bits
        self.norm1 = CosmosAdaLNZero(config.hidden_size, config.adaln_lora_dim, bits)
        self.attn1 = CosmosSelfAttention(config, image_tokens, attn_bits, stream_scale)
        self.norm2 = CosmosAdaLNZero(config.hidden_size, config.adaln_lora_dim, bits)
        self.attn2 = CosmosCrossAttention(config, image_tokens, text_tokens, attn_bits, stream_scale)
        self.norm3 = CosmosAdaLNZero(config.hidden_size, config.adaln_lora_dim, bits)
        self.ff = CosmosFFN(config, mlp_bits, stream_scale)

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        embedded_t: Tensor,
        temb: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor,
    ) -> Tensor:
        normed, gate = self.norm1(hidden, embedded_t, temb)
        hidden = add(hidden, mul(gate, self.attn1(normed, cos, sin, mask)))
        normed, gate = self.norm2(hidden, embedded_t, temb)
        hidden = add(hidden, mul(gate, self.attn2(normed, context)))
        normed, gate = self.norm3(hidden, embedded_t, temb)
        return add(hidden, mul(gate, self.ff(normed)))


class CosmosOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.linear_1 = nn.Linear(config.hidden_size, config.adaln_lora_dim, bits=bits, bias=False)
        self.linear_2 = nn.Linear(config.adaln_lora_dim, config.hidden_size * 2, bits=bits, bias=False)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_out_dim, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "linear_1.weight": CheckpointBinding("core.norm_out.linear_1.weight"),
                "linear_2.weight": CheckpointBinding("core.norm_out.linear_2.weight"),
                "proj_out.weight": CheckpointBinding("core.proj_out.weight"),
            }
        )

    def forward(self, hidden: Tensor, embedded_t: Tensor, temb: Tensor) -> Tensor:
        d = self.hidden_size
        mod = add(self.linear_2(self.linear_1(silu(embedded_t))), Slice(-1, 0, 2 * d)(temb))
        shift = Slice(-1, 0, d)(mod)
        scale = Slice(-1, d, 2 * d)(mod)
        normed = LayerNorm(d, eps=1e-6, force_fp32=True)(hidden)
        return self.proj_out(add(mul(normed, add(scale, 1.0)), shift))


def build_transformer(
    config: TransformerConfig,
    *,
    image_size: tuple[int, int] = (512, 512),
    max_position_size: tuple[int, int] | None = None,
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    stream_scale: float = DEFAULT_STREAM_SCALE,
) -> ComponentGraph:
    height, width = image_size
    if min(height, width) <= 0 or height % 16 or width % 16 or context_length <= 0 or context_length % 64:
        raise ValueError("Anima transformer requires 16-aligned image size and 64-aligned context_length")
    max_pos_h, max_pos_w = image_size if max_position_size is None else max_position_size
    post_h = height // 16
    post_w = width // 16
    image_tokens = post_h * post_w
    max_position_h = max(max_pos_h // 16, post_h)
    max_position_w = max(max_pos_w // 16, post_w)

    builder = GraphBuilder(bits)
    entry = builder.stage(
        TransformerEntry(
            config,
            image_tokens=image_tokens,
            max_position_t=1,
            max_position_h=max_position_h,
            max_position_w=max_position_w,
            bits=bits,
            stream_scale=stream_scale,
        )
    )
    blocks = builder.stage(
        CosmosBlock(
            config,
            image_tokens=image_tokens,
            text_tokens=context_length,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            stream_scale=stream_scale,
        ),
        "core.transformer_blocks",
        indices=range(config.num_layers),
    )
    output = builder.stage(CosmosOutput(config, bits))

    inputs = {
        "image_tokens": tir.TensorSpec((1, image_tokens, config.patch_in_dim)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.text_embed_dim)),
        "timesteps_proj": tir.TensorSpec((1, 1, config.hidden_size)),
        "image_position_ids": tir.TensorSpec((1, image_tokens, 3), "int32"),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_tokens)),
    }
    graph = tir.GraphBuilder(inputs)
    image_tokens_in, encoder_hidden_states, timesteps_proj, image_position_ids, image_attention_mask = graph.inputs
    hidden, embedded_t, temb, cos, sin = graph.call(
        entry, image_tokens_in, timesteps_proj, image_position_ids, outputs=5
    )
    with graph.loop(config.num_layers):
        hidden = graph.call(
            blocks,
            hidden,
            encoder_hidden_states,
            embedded_t,
            temb,
            cos,
            sin,
            image_attention_mask,
            outputs=(hidden,),
        )
    output_sample = graph.call(output, hidden, embedded_t, temb, outputs=1)
    program = graph.build({"output_sample": output_sample})

    return builder.finish(
        f"transformer_{context_length}_{width}x{height}",
        "transformer",
        program,
        inputs,
        {"output_sample": tir.TensorSpec((1, image_tokens, config.patch_out_dim))},
    )
