"""Ministral3 compute declarations with module-local logical parameters.

CheckpointBinding describes parameter sources and transforms. Backend lowering
records compiled operand bindings; config-only capture reads no tensor payloads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    QuantizationPolicy,
    Tensor,
    WeightQuantization,
    add,
    component,
    gather,
    mul,
    nn,
    program,
    reshape,
    silu,
    sub,
    transpose,
)


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class SharedPorts(Generic[T]):
    valid: T
    current: T


def _normalized_rope_scaling(hf: object) -> dict | None:
    scaling = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None)
    if not isinstance(scaling, dict):
        return scaling
    normalized = {key: value for key, value in scaling.items() if key != "rope_theta"}
    normalized["rope_type"] = normalized.pop("type", normalized.get("rope_type", "default"))
    max_positions = int(getattr(hf, "max_position_embeddings", 0))
    if normalized.get("original_max_position_embeddings") == max_positions:
        normalized.pop("original_max_position_embeddings", None)
    if normalized.get("rope_type", "default") == "default":
        return None
    return normalized


@dataclass(frozen=True)
class Ministral3CraftConfig:
    """Fields that determine the Ministral3 decoder graph structure."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    tie_word_embeddings: bool
    hidden_act: str
    attention_bias: bool
    mlp_bias: bool
    use_sliding_window: bool
    rope_scaling: dict | None
    checkpoint_namespace: str
    query_scale_beta: float
    query_scale_original_positions: int

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Ministral3CraftConfig:
        from transformers import AutoConfig

        try:
            hf = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise ValueError(f"{model_dir}: invalid or unsupported config: {exc}") from exc
        if hf.model_type not in ("ministral3", "mistral3"):
            raise ValueError(f"{model_dir}: expected model_type 'ministral3'/'mistral3', got {hf.model_type!r}")
        return cls.from_hf_config(hf)

    @classmethod
    def from_hf_config(cls, hf: object) -> Ministral3CraftConfig:
        namespace = "language_model." if getattr(hf, "model_type", "") == "mistral3" else ""
        hf = getattr(hf, "text_config", hf)
        heads = int(hf.num_attention_heads)
        hidden = int(hf.hidden_size)
        rope_parameters = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
        return cls(
            hidden_size=hidden,
            intermediate_size=int(hf.intermediate_size),
            num_hidden_layers=int(hf.num_hidden_layers),
            num_attention_heads=heads,
            num_key_value_heads=int(hf.num_key_value_heads),
            head_dim=int(getattr(hf, "head_dim", None) or hidden // heads),
            rms_norm_eps=float(hf.rms_norm_eps),
            vocab_size=int(hf.vocab_size),
            max_position_embeddings=int(getattr(hf, "max_position_embeddings", 0)),
            rope_theta=float(rope_parameters.get("rope_theta", getattr(hf, "rope_theta", 10000.0))),
            tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", False)),
            hidden_act=str(getattr(hf, "hidden_act", "silu")),
            attention_bias=bool(getattr(hf, "attention_bias", False)),
            mlp_bias=bool(getattr(hf, "mlp_bias", False)),
            use_sliding_window=bool(getattr(hf, "use_sliding_window", False) or getattr(hf, "sliding_window", None)),
            rope_scaling=_normalized_rope_scaling(hf),
            checkpoint_namespace=namespace,
            query_scale_beta=float(rope_parameters.get("llama_4_scaling_beta", 0.0)),
            query_scale_original_positions=int(
                rope_parameters.get("original_max_position_embeddings", hf.max_position_embeddings)
            ),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        """Reject structures the current craft graph does not describe."""
        problems: list[str] = []
        if not math.isfinite(self.query_scale_beta) or self.query_scale_beta < 0:
            problems.append("query_scale_beta must be finite and nonnegative")
        if self.query_scale_original_positions < 1:
            problems.append("query_scale_original_positions must be positive")
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}; craft currently describes SiLU FFNs")
        if self.attention_bias:
            problems.append("attention_bias=True is not described by the craft graph")
        if self.mlp_bias:
            problems.append("mlp_bias=True is not described by the craft graph")
        if self.use_sliding_window:
            problems.append("use_sliding_window=True is not described by the craft graph")
        if self.rope_scaling is not None and not isinstance(self.rope_scaling, dict):
            problems.append(f"rope_scaling must be an object or null, got {self.rope_scaling!r}")
        elif isinstance(self.rope_scaling, dict) and "dynamic" in str(self.rope_scaling.get("rope_type", "")):
            problems.append("dynamic rope_scaling requires a static cos/sin table")
        if self.num_hidden_layers < 1:
            problems.append("num_hidden_layers must be positive")
        if self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            problems.append("num_attention_heads must be a positive multiple of num_key_value_heads")
        if self.head_dim < 2 or self.head_dim % 2:
            problems.append("head_dim must be an even positive integer for half-rotation RoPE")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be finite and positive")
        query_size = self.num_attention_heads * self.head_dim
        key_value_size = self.num_key_value_heads * self.head_dim
        for name, size, multiple in (
            ("hidden_size", self.hidden_size, 64),
            ("intermediate_size", self.intermediate_size, 64),
            ("q_proj input", self.hidden_size, 64),
            ("q_proj output", query_size, 32),
            ("k_proj/v_proj output", key_value_size, 32),
            ("o_proj input", query_size, 64),
            ("gate_proj/up_proj output", self.intermediate_size, 32),
            ("down_proj input", self.intermediate_size, 64),
            ("lm_head output (vocab_size)", self.vocab_size, 32),
        ):
            if size % multiple:
                problems.append(f"{name}={size} must be a multiple of {multiple} for SSFP packing")
        if context_length < 2 or context_length % 64:
            problems.append("context_length must be a positive multiple of 64")
        if not sequence_lengths:
            problems.append("at least one input sequence length is required")
        for length in sequence_lengths:
            if length < 1 or length > context_length:
                problems.append(f"input sequence length {length} must be in [1, {context_length}]")
        if problems:
            raise ValueError("unsupported Ministral3 craft export: " + "; ".join(problems))


class Ministral3Attention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        sequence_length: int,
        context_length: int,
        bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
        query_scale_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.query_scale_table = query_scale_table
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, precision=policy, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, precision=policy, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, precision=policy, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, precision=policy, bias=False)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            is_causal=True,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        sequence = self.sequence_length
        heads, kv_heads, head_dim = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        query = reshape(self.q_proj(hidden), (1, sequence, heads, head_dim))
        key = reshape(self.k_proj(hidden), (1, sequence, kv_heads, head_dim))
        value = reshape(self.v_proj(hidden), (1, sequence, kv_heads, head_dim))
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        cos_table = self.cos_table.value()
        sin_table = self.sin_table.value()
        cos = reshape(DynamicSlice(sequence, 0)(cos_table, shared.valid), (1, 1, sequence, head_dim))
        sin = reshape(DynamicSlice(sequence, 0)(sin_table, shared.valid), (1, 1, sequence, head_dim))
        query = self.rope(query, cos, sin)
        query_scale = DynamicSlice(sequence, 0)(self.query_scale_table.value(), shared.valid)
        query = mul(query, reshape(query_scale, (1, 1, sequence, 1)))
        key = self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        context = self.attention(query, key, value, past_seq_length=shared.valid, current_input_length=shared.current)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, sequence, heads * head_dim))
        return self.o_proj(context)


class Ministral3MLP(nn.Module):
    def __init__(self, *, hidden_size: int, intermediate_size: int, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, precision=policy, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Ministral3DecoderLayer(nn.Model):
    """One decoder block reused for every layer through the device schedule."""

    def __init__(
        self,
        config: Ministral3CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        attention_qkvp_bits: int,
        last_token: bool = False,
    ) -> None:
        from tiiny_export.exporters.llm.ministral3.craft.weights import QueryScaleTable, RopeTable

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Ministral3Attention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=attention_bits,
            qkvp_bits=attention_qkvp_bits,
            cos_table=DerivedConstant(
                "model.rotary.cos",
                (context_length, config.head_dim),
                "float16",
                RopeTable(config, context_length, "cos"),
            ),
            sin_table=DerivedConstant(
                "model.rotary.sin",
                (context_length, config.head_dim),
                "float16",
                RopeTable(config, context_length, "sin"),
            ),
            query_scale_table=DerivedConstant(
                "model.attention.query_scale",
                (context_length, 1),
                "float16",
                QueryScaleTable(context_length, config.query_scale_beta, config.query_scale_original_positions),
            ),
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Ministral3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bits=ffn_bits,
        )
        self.last_token = last_token

    @component
    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), ports, shared))
        if self.last_token:
            attended = gather(attended, sub(shared.current, 1), dim=1)
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))


class Ministral3Head(nn.Model):
    """Final RMSNorm and LM head, one stage with a single constants row."""

    def __init__(self, config: Ministral3CraftConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            precision=QuantizationPolicy(weights=WeightQuantization(bits)),
        )
        from tiiny_craft import CheckpointBinding

        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(config.checkpoint_namespace + "model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    config.checkpoint_namespace
                    + ("model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"),
                    absolute=True,
                ),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))


class Ministral3Model(nn.Module):
    """Declare each layer locally and record the full path from ordinary Python."""

    def __init__(
        self,
        config: Ministral3CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            (
                Ministral3DecoderLayer(
                    config,
                    sequence_length=sequence_length,
                    context_length=context_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    attention_qkvp_bits=attention_qkvp_bits,
                    last_token=index == config.num_hidden_layers - 1,
                )
                for index in range(config.num_hidden_layers)
            ),
            checkpoint=config.checkpoint_namespace + "model.layers",
        )
        self.head = Ministral3Head(config, bits=head_bits)

    @program
    def forward(
        self,
        hidden: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return self.head(hidden)
