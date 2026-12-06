"""Native Craft DeepSeek-V2 MoE sliding-window text encoder for Unlimited-OCR."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    ProgramDefinition,
    Tensor,
    TensorTransform,
    add,
    component,
    define,
    gather,
    matmul,
    mul,
    nn,
    program,
    reshape,
    silu,
    softmax,
    sub,
    transpose,
)
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import QuantPrecision, kv_cache_ports


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class UnlimitedOCRPrecision(QuantPrecision):
    cache_hmfp: bool = True

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> UnlimitedOCRPrecision:
        return super().from_quant(int8=int8, quant_groups=quant_groups, moe=True, cache_hmfp=cache_hmfp)


@dataclass(frozen=True)
class UnlimitedOCRTextConfig:
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    first_k_dense_replace: int
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    tie_word_embeddings: bool = False
    sliding_window: int = 128

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> UnlimitedOCRTextConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        lang = raw.get("language_config") if isinstance(raw.get("language_config"), dict) else raw
        hidden_size = int(lang.get("hidden_size", raw["hidden_size"]))
        num_heads = int(lang.get("num_attention_heads", raw["num_attention_heads"]))
        head_dim = int(lang.get("v_head_dim", lang.get("head_dim", hidden_size // num_heads)))
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(lang.get("intermediate_size", raw["intermediate_size"])),
            moe_intermediate_size=int(lang.get("moe_intermediate_size", raw["moe_intermediate_size"])),
            num_hidden_layers=int(lang.get("num_hidden_layers", raw["num_hidden_layers"])),
            num_attention_heads=num_heads,
            num_key_value_heads=int(lang.get("num_key_value_heads", raw.get("num_key_value_heads", num_heads))),
            head_dim=head_dim,
            rms_norm_eps=float(lang.get("rms_norm_eps", raw.get("rms_norm_eps", 1e-6))),
            vocab_size=int(lang.get("vocab_size", raw["vocab_size"])),
            max_position_embeddings=int(
                lang.get("max_position_embeddings", raw.get("max_position_embeddings", 32768))
            ),
            rope_theta=float(lang.get("rope_theta", raw.get("rope_theta", 10000.0))),
            n_routed_experts=int(lang.get("n_routed_experts", raw["n_routed_experts"])),
            n_shared_experts=int(lang.get("n_shared_experts", raw.get("n_shared_experts", 0)) or 0),
            num_experts_per_tok=int(lang.get("num_experts_per_tok", raw["num_experts_per_tok"])),
            first_k_dense_replace=int(lang.get("first_k_dense_replace", raw.get("first_k_dense_replace", 0))),
            norm_topk_prob=bool(lang.get("norm_topk_prob", raw.get("norm_topk_prob", False))),
            routed_scaling_factor=float(lang.get("routed_scaling_factor", raw.get("routed_scaling_factor", 1.0))),
            tie_word_embeddings=bool(lang.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
            sliding_window=int(lang.get("sliding_window_size", raw.get("sliding_window_size", 128))),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems: list[str] = []
        if self.num_hidden_layers < 1:
            problems.append("num_hidden_layers must be positive")
        if self.num_attention_heads != self.num_key_value_heads:
            problems.append("Unlimited-OCR sliding-window attention expects MHA (num_heads == num_kv_heads)")
        if self.head_dim < 64 or self.head_dim % 64:
            problems.append("head_dim must be a positive multiple of 64")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be finite and positive")
        for name, value, mult in (
            ("hidden_size", self.hidden_size, 64),
            ("intermediate_size", self.intermediate_size, 64),
            ("moe_intermediate_size", self.moe_intermediate_size, 64),
            ("vocab_size", self.vocab_size, 32),
            ("n_routed_experts", self.n_routed_experts, 32),
        ):
            if value < mult or value % mult:
                problems.append(f"{name} must be a positive multiple of {mult}")
        if context_length < 64 or context_length % 64:
            problems.append("context_length must be a positive multiple of 64")
        if not sequence_lengths or any(length < 1 or length > context_length for length in sequence_lengths):
            problems.append("sequence_lengths must be nonempty and fit context_length")
        if problems:
            raise ValueError("unsupported Unlimited-OCR Craft export: " + "; ".join(problems))


class UnlimitedOCRSlidingWindowAttention(nn.Module):
    def __init__(self, config: UnlimitedOCRTextConfig, *, sequence_length: int, bits: Literal[4, 8]) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        attention_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, kvh, d = self.sequence_length, self.num_heads, self.num_kv_heads, self.head_dim
        q = transpose(reshape(self.q_proj(hidden), (1, s, h, d)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(hidden), (1, s, kvh, d)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, s, kvh, d)), (0, 2, 1, 3))
        q = self.rope(q, rope_cos, rope_sin)
        k = self.cache(self.rope(k, rope_cos, rope_sin), ports.key, valid_length=valid, current_length=current)
        v = self.cache(v, ports.value, valid_length=valid, current_length=current)
        scores = matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)))
        scores = add(scores, attention_mask)
        weights = softmax(scores, dim=-1)
        out = matmul(weights, v)
        return self.o_proj(reshape(transpose(out, (0, 2, 1, 3)), (1, s, h * d)))


class UnlimitedOCRDenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, bits: Literal[4, 8]) -> None:
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class UnlimitedOCRMoEMLP(nn.Module):
    def __init__(
        self,
        config: UnlimitedOCRTextConfig,
        *,
        moe_bits: Literal[4, 8],
        shared_bits: Literal[4, 8],
    ) -> None:
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = nn.Linear(config.hidden_size, config.n_routed_experts, bits=moe_bits, bias=False)
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts,
            config.num_experts_per_tok,
            bits=moe_bits,
            activation_type="silu",
            normalize_routing_weights=config.norm_topk_prob and config.num_experts_per_tok > 1,
        )
        self.experts.set_checkpoint_bindings(
            {
                f"{proj}.weight": CheckpointBinding(
                    tuple(f"{expert}.{proj}_proj.weight" for expert in range(config.n_routed_experts)),
                    transforms=(TensorTransform.stack(),),
                )
                for proj in ("gate", "up", "down")
            }
        )
        self.shared_experts = (
            UnlimitedOCRDenseMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                bits=shared_bits,
            )
            if config.n_shared_experts > 0
            else None
        )

    def forward(self, hidden: Tensor) -> Tensor:
        probs = softmax(self.gate(hidden), dim=-1)
        out = self.experts(hidden, probs)
        if self.routed_scaling_factor != 1.0:
            out = mul(out, self.routed_scaling_factor)
        if self.shared_experts is not None:
            out = add(out, self.shared_experts(hidden))
        return out


class UnlimitedOCRDecoderLayer(nn.Model):
    def __init__(
        self,
        config: UnlimitedOCRTextConfig,
        *,
        sequence_length: int,
        is_moe: bool,
        attention_bits: Literal[4, 8],
        ffn_bits: Literal[4, 8],
        moe_bits: Literal[4, 8],
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = UnlimitedOCRSlidingWindowAttention(
            config, sequence_length=sequence_length, bits=attention_bits
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            UnlimitedOCRMoEMLP(config, moe_bits=moe_bits, shared_bits=ffn_bits)
            if is_moe
            else UnlimitedOCRDenseMLP(config.hidden_size, config.intermediate_size, bits=ffn_bits)
        )

    @component
    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        attention_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        hidden = add(
            hidden,
            self.self_attn(self.input_layernorm(hidden), valid, current, attention_mask, rope_cos, rope_sin, ports),
        )
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class UnlimitedOCRHead(nn.Model):
    def __init__(self, config: UnlimitedOCRTextConfig, *, bits: Literal[4, 8]) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
                    absolute=True,
                ),
            }
        )

    @component(checkpoint="", logical="")
    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        return self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))


class UnlimitedOCRTextModel(nn.Module):
    def __init__(
        self,
        config: UnlimitedOCRTextConfig,
        *,
        sequence_length: int,
        attention_bits: Literal[4, 8],
        ffn_bits: Literal[4, 8],
        moe_bits: Literal[4, 8],
        head_bits: Literal[4, 8],
    ) -> None:
        self.layers = nn.ModuleList(
            (
                UnlimitedOCRDecoderLayer(
                    config,
                    sequence_length=sequence_length,
                    is_moe=(layer_idx >= config.first_k_dense_replace),
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    moe_bits=moe_bits,
                )
                for layer_idx in range(config.num_hidden_layers)
            ),
            checkpoint="model.layers",
        )
        self.head = UnlimitedOCRHead(config, bits=head_bits)

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        attention_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, past_seq_length, current_input_length, attention_mask, rope_cos, rope_sin, cache)
        return {"logits": self.head(hidden, current_input_length)}


@dataclass(frozen=True)
class UnlimitedOCRTextBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class UnlimitedOCRTextGraph:
    config: UnlimitedOCRTextConfig
    sequence_length: int
    context_length: int
    precision: UnlimitedOCRPrecision

    def ports_spec(self) -> CachePorts[tir.TensorSpec | tir.CacheSpec]:
        shape = (1, self.config.num_key_value_heads, self.context_length, self.config.head_dim)
        return kv_cache_ports(shape, cache_hmfp=self.precision.cache_hmfp)

    @cached_property
    def model(self) -> UnlimitedOCRTextModel:
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))
        moe_bits = self.precision.moe_weights or self.precision.ffn_weights
        return UnlimitedOCRTextModel(
            self.config,
            sequence_length=self.sequence_length,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
            moe_bits=moe_bits,
            head_bits=self.precision.head_weights,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        s = self.sequence_length
        hidden = tir.TensorSpec((1, s, self.config.hidden_size))
        length = tir.TensorSpec((1,), "int32")
        mask = tir.TensorSpec((1, 1, s, self.context_length))
        rope = tir.TensorSpec((1, 1, s, self.config.head_dim))
        caches = tuple(self.ports_spec() for _ in self.model.layers)
        return define(
            self.model,
            hidden,
            length,
            length,
            mask,
            rope,
            rope,
            caches,
        )

    def build(self) -> UnlimitedOCRTextBuild:
        return UnlimitedOCRTextBuild(self.definition.program, self.definition.weight_registry)
