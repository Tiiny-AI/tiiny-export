"""ERNIE Image Mistral3 text encoder: 25 of 26 layers with KV-cached prefill and YARN RoPE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import tiiny_ir as tir
import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from tiiny_craft import (
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    QuantizationPolicy,
    Tensor,
    WeightQuantization,
    add,
    component,
    define,
    mul,
    nn,
    program,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft import CachePorts, SharedPorts, kv_cache_ports, shared_length_ports


def _normalized_rope_scaling(text_cfg: dict) -> dict | None:
    scaling = text_cfg.get("rope_parameters") or text_cfg.get("rope_scaling")
    if not isinstance(scaling, dict):
        return None
    normalized = {key: value for key, value in scaling.items() if key != "rope_theta"}
    normalized["rope_type"] = normalized.pop("type", normalized.get("rope_type", "default"))
    if normalized.get("rope_type", "default") == "default":
        return None
    return normalized


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 3072
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    vocab_size: int = 131072
    max_position_embeddings: int = 262144
    rope_theta: float = 1e6
    rope_scaling: tuple[tuple[str, object], ...] = ()
    checkpoint_namespace: str = "language_model."

    @classmethod
    def from_dict(cls, config: dict) -> TextConfig:
        namespace = "language_model." if "text_config" in config or config.get("model_type") == "mistral3" else ""
        text = config.get("text_config", config)
        if text.get("hidden_act", "silu") != "silu" or text.get("attention_bias", False):
            raise ValueError("only SiLU bias-free Mistral/Ministral text encoders are supported")
        rope_params = text.get("rope_parameters") or text.get("rope_scaling") or {}
        scaling = _normalized_rope_scaling(text)
        scaling_items = tuple(sorted(scaling.items())) if scaling else ()
        heads = int(text["num_attention_heads"])
        hidden = int(text["hidden_size"])
        return cls(
            hidden_size=hidden,
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text.get("head_dim") or hidden // heads),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-5)),
            vocab_size=int(text["vocab_size"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 262144)),
            rope_theta=float(rope_params.get("rope_theta", text.get("rope_theta", 1e6))),
            rope_scaling=scaling_items,
            checkpoint_namespace=namespace,
        )

    @property
    def active_layers(self) -> int:
        # ERNIE Image takes the penultimate hidden state (layers[:-1], no final norm).
        return self.num_hidden_layers - 1

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.intermediate_size, self.active_layers, self.head_dim) <= 0:
            raise ValueError("text encoder dimensions and active layers must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("require integral GQA and head_dim divisible by 64")


class _RopeConfig:
    def __init__(self, config: TextConfig) -> None:
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.partial_rotary_factor = 1.0
        self.rope_parameters = dict(config.rope_scaling)

    def standardize_rope_params(self) -> dict:
        params = self.rope_parameters
        params.setdefault("rope_type", params.get("type", "default"))
        params.setdefault("rope_theta", self.rope_theta)
        params.setdefault("partial_rotary_factor", self.partial_rotary_factor)
        if params["rope_type"] in ("llama3", "yarn", "longrope"):
            params.setdefault("original_max_position_embeddings", self.max_position_embeddings)
        self.rope_parameters = params
        return params


@dataclass(frozen=True)
class TextRopeTable:
    config: TextConfig
    length: int
    component: Literal["cos", "sin"]

    def build(self) -> np.ndarray:
        scaling_dict = dict(self.config.rope_scaling)
        rope_type = str(scaling_dict.get("rope_type", "default")) if scaling_dict else "default"
        if rope_type in ROPE_INIT_FUNCTIONS:
            rope_cfg = _RopeConfig(self.config)
            inv_freq, scaling = ROPE_INIT_FUNCTIONS[rope_type](
                rope_cfg, device=torch.device("cpu"), seq_len=self.length
            )
        else:
            inv_freq = 1.0 / (
                self.config.rope_theta
                ** (torch.arange(0, self.config.head_dim, 2, dtype=torch.float32) / self.config.head_dim)
            )
            scaling = 1.0
        positions = torch.arange(self.length, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq.to(dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        value = emb.cos() if self.component == "cos" else emb.sin()
        return np.ascontiguousarray((value * scaling).to(dtype=torch.float16).numpy())


class ErnieTextAttention(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        *,
        sequence_length: int,
        bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, precision=policy, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, precision=policy, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, precision=policy, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, precision=policy, bias=False)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.kv_heads,
            is_causal=True,
            q_bits=8,
            k_bits=8,
            v_bits=8,
            p_bits=8,
        )

    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        seq = self.sequence_length
        query = transpose(reshape(self.q_proj(hidden), (1, seq, self.heads, self.head_dim)), (0, 2, 1, 3))
        key = transpose(reshape(self.k_proj(hidden), (1, seq, self.kv_heads, self.head_dim)), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, seq, self.kv_heads, self.head_dim)), (0, 2, 1, 3))
        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        query = self.rope(query, cos, sin)
        key = self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        context = self.attention(query, key, value, past_seq_length=shared.valid, current_input_length=shared.current)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, seq, self.heads * self.head_dim))
        return self.o_proj(context)


class ErnieTextMLP(nn.Module):
    def __init__(self, config: TextConfig, *, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, precision=policy, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, precision=policy, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, precision=policy, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class ErnieTextLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = ErnieTextAttention(
            config,
            sequence_length=sequence_length,
            bits=attention_bits,
            cos_table=DerivedConstant(
                "text.rotary.cos",
                (context_length, config.head_dim),
                "float16",
                TextRopeTable(config, context_length, "cos"),
            ),
            sin_table=DerivedConstant(
                "text.rotary.sin",
                (context_length, config.head_dim),
                "float16",
                TextRopeTable(config, context_length, "sin"),
            ),
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = ErnieTextMLP(config, bits=ffn_bits)

    @component
    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), ports, shared))
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))


class ErnieTextModel(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            (
                ErnieTextLayer(
                    config,
                    sequence_length=sequence_length,
                    context_length=context_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                )
                for _ in range(config.active_layers)
            ),
            checkpoint=config.checkpoint_namespace + "model.layers",
        )

    @program
    def forward(
        self,
        hidden: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return hidden


def build_text_encoder(
    config: TextConfig,
    *,
    context_length: int = 512,
    input_sequence_length: int = 256,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ProgramDefinition:
    if context_length < 64 or context_length % 64:
        raise ValueError("context_length must be a positive multiple of 64")
    if input_sequence_length < 1 or input_sequence_length > context_length:
        raise ValueError("input_sequence_length must be in [1, context_length]")
    model = ErnieTextModel(
        config,
        sequence_length=input_sequence_length,
        context_length=context_length,
        attention_bits=bits if attention_bits is None else attention_bits,
        ffn_bits=bits if ffn_bits is None else ffn_bits,
    )
    hidden_spec = tir.TensorSpec((1, input_sequence_length, config.hidden_size))
    cache_shape = (1, config.num_key_value_heads, context_length, config.head_dim)
    layer_ports = tuple(kv_cache_ports(cache_shape, cache_hmfp=False) for _ in model.layers)
    return define(model, hidden_spec, layer_ports, shared_length_ports())
