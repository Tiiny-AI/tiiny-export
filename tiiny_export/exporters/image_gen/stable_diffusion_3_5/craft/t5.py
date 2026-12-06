"""SD3.5 T5-XXL text encoder Craft graph."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    Tensor,
    add,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    reshape,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class T5Config:
    d_model: int = 4096
    d_ff: int = 10240
    d_kv: int = 64
    num_heads: int = 64
    num_layers: int = 24
    vocab_size: int = 32128
    layer_norm_epsilon: float = 1e-6
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    feed_forward_proj: str = "gated-gelu"
    dense_act_fn: str = "gelu_new"

    @property
    def inner_dim(self) -> int:
        return self.num_heads * self.d_kv

    @classmethod
    def from_dict(cls, config: dict) -> T5Config:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.d_model, self.d_ff, self.d_kv, self.num_heads, self.num_layers) <= 0:
            raise ValueError("T5 dimensions and layer counts must be positive")
        if self.d_kv % 64 or self.d_model % 64:
            raise ValueError("T5 requires 64-aligned d_kv and d_model")
        if self.feed_forward_proj != "gated-gelu":
            raise ValueError(f"unsupported T5 feed_forward_proj: {self.feed_forward_proj!r}")


@dataclass(frozen=True)
class T5RelativeBucketTable:
    sequence_length: int
    num_buckets: int
    max_distance: int

    def build(self) -> np.ndarray:
        positions = np.arange(self.sequence_length, dtype=np.int64)
        relative_position = positions[None, :] - positions[:, None]
        half_buckets = self.num_buckets // 2
        relative_buckets = (relative_position > 0).astype(np.int64) * half_buckets
        rel_abs = np.abs(relative_position)
        max_exact = half_buckets // 2
        is_small = rel_abs < max_exact
        safe_abs = np.maximum(rel_abs, 1).astype(np.float64)
        rel_large = max_exact + (
            np.log(safe_abs / max_exact)
            / math.log(self.max_distance / max_exact)
            * (half_buckets - max_exact)
        ).astype(np.int64)
        rel_large = np.minimum(rel_large, half_buckets - 1)
        relative_buckets += np.where(is_small, rel_abs, rel_large)
        return np.ascontiguousarray(relative_buckets.reshape(-1).astype(np.int32))


class T5BiasEntry(nn.Model):
    def __init__(self, config: T5Config, sequence_length: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_heads
        self.relative_attention_bias = nn.Parameter(
            (config.relative_attention_num_buckets, config.num_heads),
            binding=CheckpointBinding("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
        )
        self.bucket_indices = DerivedConstant(
            f"t5.relative_buckets_{sequence_length}_{config.relative_attention_num_buckets}_{config.relative_attention_max_distance}",
            (sequence_length * sequence_length,),
            "int32",
            T5RelativeBucketTable(
                sequence_length,
                config.relative_attention_num_buckets,
                config.relative_attention_max_distance,
            ),
        )

    def forward(self, inputs_embeds: Tensor) -> Tensor:
        del inputs_embeds
        s, h = self.sequence_length, self.num_heads
        gathered = gather(self.relative_attention_bias.value(), self.bucket_indices.value(), dim=0)
        return transpose(reshape(gathered, (1, s, s, h)), (0, 3, 1, 2))


class T5SelfAttention(nn.Module):
    def __init__(self, config: T5Config, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.heads = config.num_heads
        self.head_dim = config.d_kv
        self.inner_dim = config.inner_dim
        self.q = nn.Linear(config.d_model, self.inner_dim, bits=bits, bias=False)
        self.k = nn.Linear(config.d_model, self.inner_dim, bits=bits, bias=False)
        self.v = nn.Linear(config.d_model, self.inner_dim, bits=bits, bias=False)
        self.o = nn.Linear(self.inner_dim, config.d_model, bits=bits, bias=False)

    def forward(self, hidden: Tensor, position_bias: Tensor) -> Tensor:
        s, h, hd = self.sequence_length, self.heads, self.head_dim
        # T5 attention does not scale Q by 1/sqrt(head_dim).
        q = transpose(reshape(self.q(hidden), (1, s, h, hd)), (0, 2, 1, 3))
        k = transpose(reshape(self.k(hidden), (1, s, h, hd)), (0, 2, 3, 1))
        v = transpose(reshape(self.v(hidden), (1, s, h, hd)), (0, 2, 1, 3))
        scores = add(matmul(q, k, precision=HMFP(8, 8)), position_bias)
        probs = softmax(scores, dim=-1)
        pv_prec = HMFP(8, 8) if s % 64 == 0 else None
        attended = matmul(probs, v, precision=pv_prec)
        return self.o(reshape(transpose(attended, (0, 2, 1, 3)), (1, s, self.inner_dim)))


class T5GatedFFN(nn.Module):
    def __init__(self, config: T5Config, bits: int) -> None:
        self.approximate = config.dense_act_fn == "gelu_new"
        self.wi_0 = nn.Linear(config.d_model, config.d_ff, bits=bits, bias=False)
        self.wi_1 = nn.Linear(config.d_model, config.d_ff, bits=bits, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = mul(gelu(self.wi_0(hidden), approximate=self.approximate), self.wi_1(hidden))
        return self.wo(gated)


class T5Block(nn.Model):
    def __init__(
        self,
        config: T5Config,
        sequence_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.attn_norm = nn.RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.self_attn = T5SelfAttention(config, sequence_length, bits if attention_bits is None else attention_bits)
        self.ff_norm = nn.RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.ffn = T5GatedFFN(config, bits if ffn_bits is None else ffn_bits)
        self.set_checkpoint_bindings(
            {
                "attn_norm.weight": CheckpointBinding("layer.0.layer_norm.weight"),
                "self_attn.q.weight": CheckpointBinding("layer.0.SelfAttention.q.weight"),
                "self_attn.k.weight": CheckpointBinding("layer.0.SelfAttention.k.weight"),
                "self_attn.v.weight": CheckpointBinding("layer.0.SelfAttention.v.weight"),
                "self_attn.o.weight": CheckpointBinding("layer.0.SelfAttention.o.weight"),
                "ff_norm.weight": CheckpointBinding("layer.1.layer_norm.weight"),
                "ffn.wi_0.weight": CheckpointBinding("layer.1.DenseReluDense.wi_0.weight"),
                "ffn.wi_1.weight": CheckpointBinding("layer.1.DenseReluDense.wi_1.weight"),
                "ffn.wo.weight": CheckpointBinding("layer.1.DenseReluDense.wo.weight"),
            }
        )

    def forward(self, hidden: Tensor, position_bias: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.attn_norm(hidden), position_bias))
        return add(hidden, self.ffn(self.ff_norm(hidden)))


class T5FinalNorm(nn.Model):
    def __init__(self, config: T5Config) -> None:
        self.final_layer_norm = nn.RMSNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.set_checkpoint_bindings({"final_layer_norm.weight": CheckpointBinding("encoder.final_layer_norm.weight")})

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_layer_norm(hidden)


def build_t5(
    config: T5Config,
    *,
    sequence_length: int = 256,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0:
        raise ValueError("T5 sequence_length must be positive")
    builder = GraphBuilder(bits)
    bias_entry = builder.stage(T5BiasEntry(config, sequence_length))
    blocks = builder.stage(
        T5Block(config, sequence_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        "encoder.block",
        indices=range(config.num_layers),
    )
    final_norm = builder.stage(T5FinalNorm(config))

    inputs = {"inputs_embeds": tir.TensorSpec((1, sequence_length, config.d_model))}
    graph = tir.GraphBuilder(inputs)
    (inputs_embeds,) = graph.inputs
    position_bias = graph.call(bias_entry, inputs_embeds, outputs=1)
    hidden = inputs_embeds
    with graph.loop(config.num_layers):
        hidden = graph.call(blocks, hidden, position_bias, outputs=(hidden,))
    out = graph.call(final_norm, hidden, outputs=1)
    program = graph.build({"hidden_states": out})

    return builder.finish(
        f"t5_seq{sequence_length}",
        "t5",
        program,
        inputs,
        {"hidden_states": tir.TensorSpec((1, sequence_length, config.d_model))},
    )
