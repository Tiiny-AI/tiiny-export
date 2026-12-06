"""tiiny_craft declarations for the Qwen3-MoE decoder and output head.

The attention/output-head declarations intentionally duplicate the dense Qwen3
craft port so this model directory remains self-contained (porting rule R1).
Only the sparse expert FFN and router differ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    Tensor,
    TensorTransform,
    add,
    component,
    gather,
    nn,
    program,
    reshape,
    softmax,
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
    scaling = getattr(hf, "rope_scaling", None)
    if not isinstance(scaling, dict):
        return scaling
    normalized = {key: value for key, value in scaling.items() if key != "rope_theta"}
    max_positions = int(getattr(hf, "max_position_embeddings", 0))
    if normalized.get("original_max_position_embeddings") == max_positions:
        normalized.pop("original_max_position_embeddings", None)
    if normalized.get("rope_type", "default") == "default":
        return None
    return normalized


@dataclass(frozen=True)
class Qwen3MoeCraftConfig:
    """Fields that determine the Qwen3-MoE decoder graph structure."""

    hidden_size: int
    moe_intermediate_size: int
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
    use_sliding_window: bool
    rope_scaling: dict | None
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    decoder_sparse_step: int
    mlp_only_layers: tuple[int, ...]

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Qwen3MoeCraftConfig:
        from transformers import AutoConfig

        try:
            hf = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise ValueError(f"{model_dir}: invalid or unsupported config: {exc}") from exc
        if hf.model_type != "qwen3_moe":
            raise ValueError(f"{model_dir}: expected model_type 'qwen3_moe', got {hf.model_type!r}")
        return cls.from_hf_config(hf)

    @classmethod
    def from_hf_config(cls, hf: object) -> Qwen3MoeCraftConfig:
        heads = int(hf.num_attention_heads)
        hidden = int(hf.hidden_size)
        rope_parameters = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
        return cls(
            hidden_size=hidden,
            moe_intermediate_size=int(getattr(hf, "moe_intermediate_size", None) or hf.intermediate_size),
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
            use_sliding_window=bool(getattr(hf, "use_sliding_window", False)),
            rope_scaling=_normalized_rope_scaling(hf),
            num_experts=int(hf.num_experts),
            num_experts_per_tok=int(hf.num_experts_per_tok),
            norm_topk_prob=bool(getattr(hf, "norm_topk_prob", False)),
            decoder_sparse_step=int(getattr(hf, "decoder_sparse_step", 1)),
            mlp_only_layers=tuple(int(layer) for layer in getattr(hf, "mlp_only_layers", ())),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        """Reject structures the current craft graph does not describe."""
        problems: list[str] = []
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}; craft currently describes SiLU FFNs")
        if self.attention_bias:
            problems.append("attention_bias=True is not described by the craft graph")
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
        if self.decoder_sparse_step != 1:
            problems.append(
                f"decoder_sparse_step={self.decoder_sparse_step}; the craft graph describes every layer as sparse"
            )
        if self.mlp_only_layers:
            problems.append(f"mlp_only_layers={list(self.mlp_only_layers)} mixes dense and sparse layers")
        if self.num_experts < 1 or self.num_experts % 32:
            problems.append("num_experts must be a positive multiple of 32 for the SSFP router packing")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            problems.append("num_experts_per_tok must be in [1, num_experts]")
        query_size = self.num_attention_heads * self.head_dim
        key_value_size = self.num_key_value_heads * self.head_dim
        for name, size, multiple in (
            ("hidden_size", self.hidden_size, 64),
            ("moe_intermediate_size", self.moe_intermediate_size, 64),
            ("q_proj input", self.hidden_size, 64),
            ("q_proj output", query_size, 32),
            ("k_proj/v_proj output", key_value_size, 32),
            ("o_proj input", query_size, 64),
            ("expert gate/up output", self.moe_intermediate_size, 32),
            ("expert down input", self.moe_intermediate_size, 64),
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
            raise ValueError("unsupported Qwen3-MoE craft export: " + "; ".join(problems))


class Qwen3MoeAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        sequence_length: int,
        context_length: int,
        rms_norm_eps: float,
        bits: int,
        qkvp_bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)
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
        query = transpose(self.q_norm(query), (0, 2, 1, 3))
        key = transpose(self.k_norm(key), (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        cos_table = tir.constant("model.rotary.cos", tir.TensorSpec((self.context_length, head_dim)))
        sin_table = tir.constant("model.rotary.sin", tir.TensorSpec((self.context_length, head_dim)))
        cos = reshape(DynamicSlice(sequence, 0)(cos_table, shared.valid), (1, 1, sequence, head_dim))
        sin = reshape(DynamicSlice(sequence, 0)(sin_table, shared.valid), (1, 1, sequence, head_dim))
        query = self.rope(query, cos, sin)
        key = self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        context = self.attention(query, key, value, past_seq_length=shared.valid, current_input_length=shared.current)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, sequence, heads * head_dim))
        return self.o_proj(context)


class Qwen3MoeMLP(nn.Module):
    def __init__(self, config: Qwen3MoeCraftConfig, *, bits: int) -> None:
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bits=bits, bias=False)
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            bits=bits,
            normalize_routing_weights=config.norm_topk_prob,
        )
        self.experts.set_checkpoint_bindings(
            {
                f"{projection}.weight": CheckpointBinding(
                    tuple(f"{expert}.{projection}_proj.weight" for expert in range(config.num_experts)),
                    transforms=(TensorTransform.stack(),),
                )
                for projection in ("gate", "up", "down")
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.experts(hidden, softmax(self.gate(hidden), dim=-1))


class Qwen3MoeDecoderLayer(nn.Model):
    """One sparse decoder block reused for every layer through the device schedule."""

    def __init__(
        self,
        config: Qwen3MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        moe_bits: int,
        attention_qkvp_bits: int,
        last_token: bool = False,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3MoeAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            sequence_length=sequence_length,
            context_length=context_length,
            rms_norm_eps=config.rms_norm_eps,
            bits=attention_bits,
            qkvp_bits=attention_qkvp_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MoeMLP(config, bits=moe_bits)
        self.last_token = last_token
        from tiiny_export.exporters.llm.qwen3_moe.craft.weights import RopeTable

        self.rotary_cos = DerivedConstant(
            "model.rotary.cos", (context_length, config.head_dim), "float16", RopeTable(config, context_length, "cos")
        )
        self.rotary_sin = DerivedConstant(
            "model.rotary.sin", (context_length, config.head_dim), "float16", RopeTable(config, context_length, "sin")
        )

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
        normalized = self.post_attention_layernorm(attended)
        return add(attended, self.mlp(normalized))


class Qwen3MoeHead(nn.Model):
    """Final RMSNorm and LM head, one stage with a single constants row."""

    def __init__(self, config: Qwen3MoeCraftConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight", absolute=True
                ),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))


class Qwen3MoeModel(nn.Module):
    def __init__(
        self,
        config: Qwen3MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int,
        moe_bits: int,
        head_bits: int,
        attention_qkvp_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            (
                Qwen3MoeDecoderLayer(
                    config,
                    sequence_length=sequence_length,
                    context_length=context_length,
                    attention_bits=attention_bits,
                    moe_bits=moe_bits,
                    attention_qkvp_bits=attention_qkvp_bits,
                    last_token=index == config.num_hidden_layers - 1,
                )
                for index in range(config.num_hidden_layers)
            ),
            checkpoint="model.layers",
        )
        self.head = Qwen3MoeHead(config, bits=head_bits)

    @program
    def forward(self, hidden: Tensor, caches: tuple[CachePorts[Tensor], ...], shared: SharedPorts[Tensor]) -> Tensor:
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return self.head(hidden)
