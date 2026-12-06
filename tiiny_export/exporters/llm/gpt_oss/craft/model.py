"""tiiny_craft declarations for GPT-OSS decoder and head graphs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    GroupMatMul,
    MaskedAdd,
    SinksMaskedSoftmax,
    SinksSoftmax,
    Tensor,
    TensorTransform,
    add,
    gather,
    mul,
    nn,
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
class DualCachePorts(Generic[T]):
    sliding_key: T
    sliding_value: T
    full_key: T
    full_value: T


class GptOssRope(nn.Model):
    """Slice the shared RoPE tables once per graph invocation."""

    def __init__(self, *, sequence_length: int, context_length: int, head_dim: int) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.head_dim = head_dim

    def forward(
        self,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        cos_table = tir.constant("model.rotary.cos", tir.TensorSpec((self.context_length, self.head_dim)))
        sin_table = tir.constant("model.rotary.sin", tir.TensorSpec((self.context_length, self.head_dim)))
        cos = reshape(
            DynamicSlice(self.sequence_length, 0)(cos_table, valid),
            (1, 1, self.sequence_length, self.head_dim),
        )
        sin = reshape(
            DynamicSlice(self.sequence_length, 0)(sin_table, valid),
            (1, 1, self.sequence_length, self.head_dim),
        )
        return cos, sin


def _normalized_rope_scaling(hf: object) -> dict | None:
    scaling = getattr(hf, "rope_scaling", None)
    if not isinstance(scaling, dict):
        return scaling
    normalized = {key: value for key, value in scaling.items() if key != "rope_theta"}
    max_positions = int(getattr(hf, "max_position_embeddings", 0))
    if normalized.get("original_max_position_embeddings") == max_positions:
        normalized.pop("original_max_position_embeddings", None)
    return normalized


@dataclass(frozen=True)
class GptOssCraftConfig:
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
    sliding_window: int
    layer_types: tuple[str, ...]
    num_local_experts: int
    num_experts_per_tok: int
    swiglu_limit: float
    rope_scaling: dict | None

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> GptOssCraftConfig:
        from transformers import AutoConfig

        try:
            hf = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise ValueError(f"{model_dir}: invalid or unsupported config: {exc}") from exc
        if hf.model_type != "gpt_oss":
            raise ValueError(f"{model_dir}: expected model_type 'gpt_oss', got {hf.model_type!r}")
        return cls.from_hf_config(hf)

    @classmethod
    def from_hf_config(cls, hf: object) -> GptOssCraftConfig:
        rope_parameters = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
        heads = int(hf.num_attention_heads)
        hidden = int(hf.hidden_size)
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
            rope_theta=float(rope_parameters.get("rope_theta", getattr(hf, "rope_theta", 150000.0))),
            tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", False)),
            hidden_act=str(getattr(hf, "hidden_act", "silu")),
            attention_bias=bool(getattr(hf, "attention_bias", True)),
            sliding_window=int(getattr(hf, "sliding_window", 0) or 0),
            layer_types=tuple(getattr(hf, "layer_types", ())),
            num_local_experts=int(hf.num_local_experts),
            num_experts_per_tok=int(hf.num_experts_per_tok),
            swiglu_limit=float(getattr(hf, "swiglu_limit", 7.0)),
            rope_scaling=_normalized_rope_scaling(hf),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems: list[str] = []
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}; craft describes SiLU/GLU-OSS experts")
        if not self.attention_bias:
            problems.append("attention_bias=False is not described by this gpt-oss craft graph")
        if self.sliding_window < 1:
            problems.append("sliding_window must be positive")
        if self.num_hidden_layers < 2 or self.num_hidden_layers % 2:
            problems.append("gpt-oss layer count must be even for sliding/full pairs")
        if len(self.layer_types) != self.num_hidden_layers:
            problems.append("layer_types length must equal num_hidden_layers")
        elif any(
            self.layer_types[index] != expected
            for index, expected in enumerate(
                "sliding_attention" if index % 2 == 0 else "full_attention" for index in range(self.num_hidden_layers)
            )
        ):
            problems.append("layer_types must alternate sliding_attention/full_attention starting sliding")
        if self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            problems.append("num_attention_heads must be a positive multiple of num_key_value_heads")
        if self.head_dim < 2 or self.head_dim % 2:
            problems.append("head_dim must be even for half-rotation RoPE")
        if self.num_local_experts < 1 or not 1 <= self.num_experts_per_tok <= self.num_local_experts:
            problems.append("num_local_experts/top-k are invalid")
        if not math.isfinite(self.swiglu_limit) or self.swiglu_limit <= 0:
            problems.append("swiglu_limit must be positive")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be positive")
        if self.rope_scaling is not None and not isinstance(self.rope_scaling, dict):
            problems.append(f"rope_scaling must be an object or null, got {self.rope_scaling!r}")
        elif isinstance(self.rope_scaling, dict) and "dynamic" in str(self.rope_scaling.get("rope_type", "")):
            problems.append("dynamic rope_scaling requires a static cos/sin table")
        if self.intermediate_size % 64 or self.hidden_size % 64:
            problems.append("hidden_size and intermediate_size must be multiples of 64")
        if context_length < self.sliding_window:
            problems.append("context_length must be at least sliding_window")
        for length in sequence_lengths:
            if length < 1 or length > context_length:
                problems.append(f"input sequence length {length} must be in [1, {context_length}]")
        if problems:
            raise ValueError("; ".join(problems))

    @property
    def sliding_indices(self) -> tuple[int, ...]:
        return tuple(index for index, kind in enumerate(self.layer_types) if kind == "sliding_attention")

    @property
    def full_indices(self) -> tuple[int, ...]:
        return tuple(index for index, kind in enumerate(self.layer_types) if kind == "full_attention")


class GptOssAttention(nn.Module):
    def __init__(
        self,
        config: GptOssCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        sliding_window: int | None,
        bits: int,
        qkvp_bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * config.head_dim, bits=bits, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bits=bits, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bits=bits, bias=True)
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bits=bits, bias=True)
        self.sliding_window = sliding_window
        self.kv_scale = 1.0 / math.sqrt(config.head_dim)
        self.sinks = nn.Parameter((config.num_attention_heads,))
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(
            axis=2,
            need_align=True,
            write_back=True,
            max_attention_length=sliding_window or 0,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        valid: Tensor,
        current: Tensor,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        sequence = self.sequence_length
        heads, kv_heads, head_dim = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        if cos is None or sin is None:
            cos_table = tir.constant("model.rotary.cos", tir.TensorSpec((self.context_length, head_dim)))
            sin_table = tir.constant("model.rotary.sin", tir.TensorSpec((self.context_length, head_dim)))
            cos = reshape(DynamicSlice(sequence, 0)(cos_table, valid), (1, 1, sequence, head_dim))
            sin = reshape(DynamicSlice(sequence, 0)(sin_table, valid), (1, 1, sequence, head_dim))
        query = reshape(self.q_proj(hidden), (1, sequence, heads, head_dim))
        key = reshape(self.k_proj(hidden), (1, sequence, kv_heads, head_dim))
        value = reshape(self.v_proj(hidden), (1, sequence, kv_heads, head_dim))
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        query = self.rope(query, cos, sin)
        key = self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)
        sink = reshape(self.sinks.value(), (1, heads, 1, 1))
        groups = heads // kv_heads
        query = mul(query, self.kv_scale)
        key = transpose(key, (0, 1, 3, 2))
        scores = GroupMatMul(groups)(query, key)
        if self.sliding_window is not None:
            assert mask is not None
            scores = MaskedAdd()(scores, mask)
            probabilities = SinksSoftmax(dim=-1)(scores, sinks=sink)
        else:
            probabilities = SinksMaskedSoftmax(dim=-1)(scores, valid, sinks=sink)
        context = GroupMatMul(groups)(probabilities, value)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, sequence, heads * head_dim))
        return self.o_proj(context)


class GptOssExperts(nn.MoE):
    def __init__(self, config: GptOssCraftConfig, *, bits: int) -> None:
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.num_local_experts,
            config.num_experts_per_tok,
            bits=bits,
            bias=True,
            activation_type="glu_oss",
            limit=config.swiglu_limit,
            bfp="g32e8s11",
        )
        bindings = {
            "down.weight": CheckpointBinding("down_proj", transforms=(TensorTransform.transpose(0, 2, 1),)),
            "down.bias": CheckpointBinding("down_proj_bias"),
        }
        for projection, column in (("gate", 0), ("up", 1)):
            bindings[f"{projection}.weight"] = CheckpointBinding(
                "gate_up_proj",
                transforms=(
                    TensorTransform.select(axis=2, start=column, step=2),
                    TensorTransform.transpose(0, 2, 1),
                ),
            )
            bindings[f"{projection}.bias"] = CheckpointBinding(
                "gate_up_proj_bias", transforms=(TensorTransform.select(axis=1, start=column, step=2),)
            )
        self.set_checkpoint_bindings(bindings)


class GptOssMLP(nn.Module):
    def __init__(self, config: GptOssCraftConfig, *, bits: int) -> None:
        self.router = nn.Linear(config.hidden_size, config.num_local_experts, bits=bits, bias=True)
        self.experts = GptOssExperts(config, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.experts(hidden, softmax(self.router(hidden), dim=-1))


class GptOssDecoderLayer(nn.Model):
    def __init__(
        self,
        config: GptOssCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        sliding_window: int | None,
        attention_bits: int,
        moe_bits: int,
        attention_qkvp_bits: int,
        last_token: bool = False,
        rope_external: bool = False,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GptOssAttention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            sliding_window=sliding_window,
            bits=attention_bits,
            qkvp_bits=attention_qkvp_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = GptOssMLP(config, bits=moe_bits)
        self.last_token = last_token
        if rope_external:
            self.forward = self._forward_sliding if sliding_window is not None else self._forward_full
        else:
            self.forward = self._forward_sliding_internal if sliding_window is not None else self._forward_full_internal

    def _forward_sliding(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = add(
            hidden,
            self.self_attn.forward(self.input_layernorm(hidden), ports, past, current, cos, sin, mask),
        )
        if self.last_token:
            attended = gather(attended, sub(current, 1), dim=1)
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))

    def _forward_full(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = add(
            hidden,
            self.self_attn.forward(self.input_layernorm(hidden), ports, past, current, cos, sin),
        )
        if self.last_token:
            attended = gather(attended, sub(current, 1), dim=1)
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))

    def _forward_sliding_internal(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        mask: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = add(
            hidden,
            self.self_attn.forward(self.input_layernorm(hidden), ports, past, current, mask=mask),
        )
        if self.last_token:
            attended = gather(attended, sub(current, 1), dim=1)
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))

    def _forward_full_internal(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = add(
            hidden,
            self.self_attn.forward(self.input_layernorm(hidden), ports, past, current),
        )
        if self.last_token:
            attended = gather(attended, sub(current, 1), dim=1)
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))


class GptOssMergedLoop(nn.Model):
    def __init__(self, sliding: GptOssDecoderLayer, full: GptOssDecoderLayer) -> None:
        self.sliding = sliding
        self.full = full

    def forward(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: DualCachePorts[Tensor],
    ) -> Tensor:
        hidden = self.sliding._forward_sliding(
            hidden, past, current, mask, cos, sin, CachePorts(ports.sliding_key, ports.sliding_value)
        )
        return self.full._forward_full(hidden, past, current, cos, sin, CachePorts(ports.full_key, ports.full_value))

    def weights_for(self, pairs):
        return tuple(
            self.parameter_schema().combine(
                sliding=self.sliding.weights(
                    logical_prefix=f"layers.{sliding}", checkpoint_prefix=f"model.layers.{sliding}"
                ),
                full=self.full.weights(logical_prefix=f"layers.{full}", checkpoint_prefix=f"model.layers.{full}"),
            )
            for sliding, full in pairs
        )


class GptOssMergedTail(nn.Model):
    def __init__(
        self,
        sliding: GptOssDecoderLayer,
        last: GptOssDecoderLayer,
        head: GptOssHead,
    ) -> None:
        self.sliding = sliding
        self.last = last
        self.head = head

    def forward(
        self,
        hidden: Tensor,
        past: Tensor,
        current: Tensor,
        mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: DualCachePorts[Tensor],
    ) -> Tensor:
        hidden = self.sliding._forward_sliding(
            hidden, past, current, mask, cos, sin, CachePorts(ports.sliding_key, ports.sliding_value)
        )
        hidden = self.last._forward_full(hidden, past, current, cos, sin, CachePorts(ports.full_key, ports.full_value))
        return self.head.forward(hidden)

    def weights_for(self, sliding_index: int, full_index: int):
        return self.parameter_schema().combine(
            sliding=self.sliding.weights(
                logical_prefix=f"layers.{sliding_index}", checkpoint_prefix=f"model.layers.{sliding_index}"
            ),
            last=self.last.weights(
                logical_prefix=f"layers.{full_index}", checkpoint_prefix=f"model.layers.{full_index}"
            ),
            head=self.head.weights(logical_prefix="head"),
        )


class GptOssHead(nn.Model):
    def __init__(self, config: GptOssCraftConfig, *, bits: int) -> None:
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

    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))
