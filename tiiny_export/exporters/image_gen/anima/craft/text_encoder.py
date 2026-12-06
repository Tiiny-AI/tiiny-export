"""Anima text encoder: 28-layer Qwen3Model + 6-layer cross-attention LLM adapter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    RoPE,
    Tensor,
    add,
    gelu,
    group_matmul,
    masked_softmax,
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
class TextConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 28
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    vocab_size: int = 151936

    @classmethod
    def from_dict(cls, config: dict) -> TextConfig:
        if config.get("hidden_act", "silu") != "silu" or config.get("attention_bias", False):
            raise ValueError("only the Anima Qwen3 SiLU/bias-free encoder is supported")
        return cls(**{name: config[name] for name in cls.__dataclass_fields__ if name in config})

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.head_dim,
                self.num_attention_heads,
                self.num_key_value_heads,
            )
            <= 0
        ):
            raise ValueError("text encoder dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("require integral GQA and head_dim divisible by 64")


@dataclass(frozen=True)
class AdapterConfig:
    adapter_vocab_size: int = 32128
    adapter_dim: int = 1024
    adapter_layers: int = 6
    adapter_heads: int = 16
    text_embed_dim: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, config: dict) -> AdapterConfig:
        return cls(**{name: config[name] for name in cls.__dataclass_fields__ if name in config})

    @property
    def head_dim(self) -> int:
        return self.adapter_dim // self.adapter_heads

    def __post_init__(self) -> None:
        if min(self.adapter_dim, self.adapter_layers, self.adapter_heads, self.text_embed_dim) <= 0:
            raise ValueError("adapter dimensions and layer counts must be positive")
        if self.adapter_dim % self.adapter_heads or self.head_dim % 64:
            raise ValueError("adapter head_dim must be a positive multiple of 64")


@dataclass(frozen=True)
class RopeTable:
    length: int
    width: int
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inverse = 1.0 / (self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32) / self.width))
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32), inverse)
        angles = torch.cat((angles, angles), dim=-1)
        return (angles.sin() if self.sine else angles.cos()).half().numpy().reshape(1, self.length, 1, self.width)


class QwenRopeSlice(nn.Model):
    def __init__(self, config: TextConfig, *, max_length: int, input_length: int) -> None:
        self.input_length = input_length
        self.cosine = DerivedConstant(
            "text.rope.cos",
            (1, max_length, 1, config.head_dim),
            "float16",
            RopeTable(max_length, config.head_dim, config.rope_theta, False),
        )
        self.sine = DerivedConstant(
            "text.rope.sin",
            (1, max_length, 1, config.head_dim),
            "float16",
            RopeTable(max_length, config.head_dim, config.rope_theta, True),
        )

    def forward(self, past_seq_length: Tensor) -> tuple[Tensor, Tensor]:
        slicer = DynamicSlice(valid_length=self.input_length, axes=1, steps=1)
        return slicer(self.cosine.value(), past_seq_length), slicer(self.sine.value(), past_seq_length)


class QwenAttention(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)

    def forward(
        self, hidden: Tensor, cosine: Tensor, sine: Tensor, past_seq_length: Tensor
    ) -> Tensor:
        query = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = group_matmul(query, key, self.heads // self.kv_heads, precision=HMFP(8, 8))
        probs = masked_softmax(scores, past_seq_length)
        attended = group_matmul(probs, value, self.heads // self.kv_heads, precision=HMFP(8, 8))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class QwenMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class QwenLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = QwenAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = QwenMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(
        self, hidden: Tensor, cosine: Tensor, sine: Tensor, past_seq_length: Tensor
    ) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cosine, sine, past_seq_length))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class QwenOutputNorm(nn.Model):
    def __init__(self, config: TextConfig) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class AdapterAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        heads: int,
        q_len: int,
        kv_len: int,
        bits: int,
        eps: float,
    ) -> None:
        self.heads = heads
        self.head_dim = dim // heads
        self.q_len = q_len
        self.kv_len = kv_len
        self.q_proj = nn.Linear(dim, dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(context_dim, dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(context_dim, dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(dim, dim, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        q_cos: Tensor,
        q_sin: Tensor,
        k_cos: Tensor,
        k_sin: Tensor,
    ) -> Tensor:
        query = self.q_norm(reshape(self.q_proj(hidden), (1, self.q_len, self.heads, self.head_dim)))
        key = self.k_norm(reshape(self.k_proj(context), (1, self.kv_len, self.heads, self.head_dim)))
        value = transpose(reshape(self.v_proj(context), (1, self.kv_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        query = mul(transpose(RoPE()(query, q_cos, q_sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(RoPE()(key, k_cos, k_sin), (0, 2, 3, 1))
        probs = softmax(matmul(query, key, precision=HMFP(8, 8)), dim=-1)
        attended = matmul(probs, value, precision=HMFP(8, 8))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.q_len, self.heads * self.head_dim)))


class AdapterMLP(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.fc1 = nn.Linear(dim, dim * 4, bits=bits, bias=True)
        self.fc2 = nn.Linear(dim * 4, dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "fc1.weight": CheckpointBinding("0.weight"),
                "fc1.bias": CheckpointBinding("0.bias"),
                "fc2.weight": CheckpointBinding("2.weight"),
                "fc2.bias": CheckpointBinding("2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(gelu(self.fc1(hidden), approximate=False))


class AdapterBlock(nn.Model):
    def __init__(
        self,
        config: AdapterConfig,
        *,
        source_length: int,
        target_length: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        attn_bits = bits if attention_bits is None else attention_bits
        mlp_bits = bits if ffn_bits is None else ffn_bits
        self.target_cos = DerivedConstant(
            "adapter.rope.target_cos",
            (1, target_length, 1, config.head_dim),
            "float16",
            RopeTable(target_length, config.head_dim, config.rope_theta, False),
        )
        self.target_sin = DerivedConstant(
            "adapter.rope.target_sin",
            (1, target_length, 1, config.head_dim),
            "float16",
            RopeTable(target_length, config.head_dim, config.rope_theta, True),
        )
        self.source_cos = DerivedConstant(
            "adapter.rope.source_cos",
            (1, source_length, 1, config.head_dim),
            "float16",
            RopeTable(source_length, config.head_dim, config.rope_theta, False),
        )
        self.source_sin = DerivedConstant(
            "adapter.rope.source_sin",
            (1, source_length, 1, config.head_dim),
            "float16",
            RopeTable(source_length, config.head_dim, config.rope_theta, True),
        )
        self.norm_self_attn = nn.RMSNorm(config.adapter_dim, eps=config.rms_norm_eps)
        self.self_attn = AdapterAttention(
            config.adapter_dim,
            config.adapter_dim,
            config.adapter_heads,
            target_length,
            target_length,
            attn_bits,
            config.rms_norm_eps,
        )
        self.norm_cross_attn = nn.RMSNorm(config.adapter_dim, eps=config.rms_norm_eps)
        self.cross_attn = AdapterAttention(
            config.adapter_dim,
            config.text_embed_dim,
            config.adapter_heads,
            target_length,
            source_length,
            attn_bits,
            config.rms_norm_eps,
        )
        self.norm_mlp = nn.RMSNorm(config.adapter_dim, eps=config.rms_norm_eps)
        self.mlp = AdapterMLP(config.adapter_dim, mlp_bits)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        t_cos, t_sin = self.target_cos.value(), self.target_sin.value()
        s_cos, s_sin = self.source_cos.value(), self.source_sin.value()
        normed_sa = self.norm_self_attn(hidden)
        hidden = add(hidden, self.self_attn(normed_sa, normed_sa, t_cos, t_sin, t_cos, t_sin))
        hidden = add(hidden, self.cross_attn(self.norm_cross_attn(hidden), context, t_cos, t_sin, s_cos, s_sin))
        return add(hidden, self.mlp(self.norm_mlp(hidden)))


class AdapterOutput(nn.Model):
    def __init__(self, config: AdapterConfig, bits: int) -> None:
        self.out_proj = nn.Linear(config.adapter_dim, config.adapter_dim, bits=bits, bias=True)
        self.norm = nn.RMSNorm(config.adapter_dim, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, weights: Tensor) -> Tensor:
        return mul(self.norm(self.out_proj(hidden)), weights)


def build_text_encoder(
    text_config: TextConfig,
    adapter_config: AdapterConfig,
    *,
    context_length: int = 512,
    input_sequence_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if min(context_length, input_sequence_length) < 64 or context_length % 64 or input_sequence_length % 64:
        raise ValueError("context_length and input_sequence_length must be positive multiples of 64")
    max_length = max(context_length, input_sequence_length)

    builder = GraphBuilder(bits)
    rope_stage = builder.stage(QwenRopeSlice(text_config, max_length=max_length, input_length=input_sequence_length))
    qwen_layers = builder.stage(
        QwenLayer(text_config, input_sequence_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        "layers",
        indices=range(text_config.num_hidden_layers),
    )
    qwen_norm = builder.stage(QwenOutputNorm(text_config))
    adapter_blocks = builder.stage(
        AdapterBlock(
            adapter_config,
            source_length=input_sequence_length,
            target_length=context_length,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "llm_adapter.blocks",
        indices=range(adapter_config.adapter_layers),
    )
    adapter_out = builder.stage(AdapterOutput(adapter_config, bits), "llm_adapter")

    inputs = {
        "inputs_embeds": tir.TensorSpec((1, input_sequence_length, text_config.hidden_size)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "t5xxl_embeds": tir.TensorSpec((1, context_length, adapter_config.adapter_dim)),
        "t5xxl_weights": tir.TensorSpec((1, context_length, 1)),
    }
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, past_seq_length, _current_input_length, t5xxl_embeds, t5xxl_weights = graph.inputs
    q_cos, q_sin = graph.call(rope_stage, past_seq_length, outputs=2)
    qwen_hidden = inputs_embeds
    with graph.loop(text_config.num_hidden_layers):
        qwen_hidden = graph.call(qwen_layers, qwen_hidden, q_cos, q_sin, past_seq_length, outputs=(qwen_hidden,))
    qwen_hidden = graph.call(qwen_norm, qwen_hidden, outputs=1)

    adapted = t5xxl_embeds
    with graph.loop(adapter_config.adapter_layers):
        adapted = graph.call(adapter_blocks, adapted, qwen_hidden, outputs=(adapted,))
    encoder_hidden_states = graph.call(adapter_out, adapted, t5xxl_weights, outputs=1)
    program = graph.build({"encoder_hidden_states": encoder_hidden_states})

    return builder.finish(
        f"text_encoder_{context_length}_{input_sequence_length}",
        "text_encoder",
        program,
        inputs,
        {"encoder_hidden_states": tir.TensorSpec((1, context_length, adapter_config.adapter_dim))},
    )
