"""tiiny_craft declarations for Nemotron 3 Embedding bidirectional Ministral3 graphs.

Unlike causal LLM decoders, Nemotron 3 Embed runs bidirectional self-attention
without KV caches, applies Llama-4 query position scaling and YaRN RoPE, and
ends with masked mean pooling followed by L2 normalization.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    Normalization,
    QuantizationPolicy,
    ScaledDotProductAttention,
    Tensor,
    WeightQuantization,
    add,
    component,
    div,
    mul,
    nn,
    program,
    reduce_sum,
    reshape,
    silu,
    transpose,
)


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


def _detect_checkpoint_prefix(model_dir: Path) -> str:
    """Inspect checkpoint index/header metadata (without reading payloads) for a ``model.`` prefix."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        if "model.embed_tokens.weight" in weight_map or any(k.startswith("model.layers.") for k in weight_map):
            return "model."
        return ""
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="numpy") as handle:
            keys = set(handle.keys())
        if "model.embed_tokens.weight" in keys or any(k.startswith("model.layers.") for k in keys):
            return "model."
    return ""


@dataclass(frozen=True)
class Nemotron3EmbeddingCraftConfig:
    """Fields that determine the Nemotron 3 Embedding bidirectional encoder graph."""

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
    hidden_act: str
    attention_bias: bool
    mlp_bias: bool
    use_sliding_window: bool
    rope_scaling: dict | None
    query_scale_beta: float
    query_scale_original_positions: int
    checkpoint_prefix: str = ""

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Nemotron3EmbeddingCraftConfig:
        from transformers import AutoConfig

        root = Path(model_dir)
        try:
            hf = AutoConfig.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise ValueError(f"{model_dir}: invalid or unsupported config: {exc}") from exc
        if hf.model_type not in ("ministral3", "mistral3"):
            raise ValueError(f"{model_dir}: expected model_type 'ministral3'/'mistral3', got {hf.model_type!r}")
        return cls.from_hf_config(hf, checkpoint_prefix=_detect_checkpoint_prefix(root))

    @classmethod
    def from_hf_config(cls, hf: object, *, checkpoint_prefix: str = "") -> Nemotron3EmbeddingCraftConfig:
        hf = getattr(hf, "text_config", hf)
        heads = int(hf.num_attention_heads)
        hidden = int(hf.hidden_size)
        rope_parameters = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None) or {}
        max_pos = int(getattr(hf, "max_position_embeddings", 0))
        return cls(
            hidden_size=hidden,
            intermediate_size=int(hf.intermediate_size),
            num_hidden_layers=int(hf.num_hidden_layers),
            num_attention_heads=heads,
            num_key_value_heads=int(hf.num_key_value_heads),
            head_dim=int(getattr(hf, "head_dim", None) or hidden // heads),
            rms_norm_eps=float(hf.rms_norm_eps),
            vocab_size=int(hf.vocab_size),
            max_position_embeddings=max_pos,
            rope_theta=float(rope_parameters.get("rope_theta", getattr(hf, "rope_theta", 10000.0))),
            hidden_act=str(getattr(hf, "hidden_act", "silu")),
            attention_bias=bool(getattr(hf, "attention_bias", False)),
            mlp_bias=bool(getattr(hf, "mlp_bias", False)),
            use_sliding_window=bool(getattr(hf, "use_sliding_window", False) or getattr(hf, "sliding_window", None)),
            rope_scaling=_normalized_rope_scaling(hf),
            query_scale_beta=float(rope_parameters.get("llama_4_scaling_beta", 0.0)),
            query_scale_original_positions=int(
                rope_parameters.get("original_max_position_embeddings", max_pos or 16384)
            ),
            checkpoint_prefix=checkpoint_prefix,
        )

    def validate(self, *, sequence_lengths: tuple[int, ...]) -> None:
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
        ):
            if size % multiple:
                problems.append(f"{name}={size} must be a multiple of {multiple} for SSFP packing")
        if not sequence_lengths:
            problems.append("at least one input sequence length is required")
        for length in sequence_lengths:
            if length < 64 or length % 64:
                problems.append(f"input sequence length {length} must be a positive multiple of 64")
        if problems:
            raise ValueError("unsupported Nemotron 3 Embedding craft export: " + "; ".join(problems))


class Nemotron3EmbeddingAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        sequence_length: int,
        bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
        query_scale_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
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
        self.attention = ScaledDotProductAttention(scale=1.0 / math.sqrt(head_dim), layout="BHSD")

    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        sequence = self.sequence_length
        heads, kv_heads, head_dim = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        query = transpose(reshape(self.q_proj(hidden), (1, sequence, heads, head_dim)), (0, 2, 1, 3))
        key = transpose(reshape(self.k_proj(hidden), (1, sequence, kv_heads, head_dim)), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, sequence, kv_heads, head_dim)), (0, 2, 1, 3))
        cos = reshape(self.cos_table.value(), (1, 1, sequence, head_dim))
        sin = reshape(self.sin_table.value(), (1, 1, sequence, head_dim))
        query = self.rope(query, cos, sin)
        query_scale = reshape(self.query_scale_table.value(), (1, 1, sequence, 1))
        query = mul(query, query_scale)
        key = self.rope(key, cos, sin)
        context = self.attention(query, key, value, attention_mask)
        context = reshape(transpose(context, (0, 2, 1, 3)), (1, sequence, heads * head_dim))
        return self.o_proj(context)


class Nemotron3EmbeddingMLP(nn.Module):
    def __init__(self, *, hidden_size: int, intermediate_size: int, bits: int) -> None:
        policy = QuantizationPolicy(weights=WeightQuantization(bits))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, precision=policy, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, precision=policy, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Nemotron3EmbeddingLayer(nn.Model):
    """One bidirectional encoder block reused across layers through the device schedule."""

    def __init__(
        self,
        config: Nemotron3EmbeddingCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        from .weights import QueryScaleTable, RopeTable

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Nemotron3EmbeddingAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            sequence_length=sequence_length,
            bits=attention_bits,
            cos_table=DerivedConstant(
                f"model.rotary.s{sequence_length}.cos",
                (sequence_length, config.head_dim),
                "float16",
                RopeTable(config, sequence_length, "cos"),
            ),
            sin_table=DerivedConstant(
                f"model.rotary.s{sequence_length}.sin",
                (sequence_length, config.head_dim),
                "float16",
                RopeTable(config, sequence_length, "sin"),
            ),
            query_scale_table=DerivedConstant(
                f"model.attention.s{sequence_length}.query_scale",
                (sequence_length, 1),
                "float16",
                QueryScaleTable(sequence_length, config.query_scale_beta, config.query_scale_original_positions),
            ),
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Nemotron3EmbeddingMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bits=ffn_bits,
        )

    @component
    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        attended = add(hidden, self.self_attn.forward(self.input_layernorm(hidden), attention_mask))
        return add(attended, self.mlp.forward(self.post_attention_layernorm(attended)))


class Nemotron3EmbeddingHead(nn.Model):
    """Final RMSNorm, masked mean pooling over sequence tokens, and L2 normalization."""

    def __init__(self, config: Nemotron3EmbeddingCraftConfig, *, sequence_length: int) -> None:
        self.sequence_length = sequence_length
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.l2_norm = Normalization(p=2, dim=-1, eps=5e-5, force_fp32=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(f"{config.checkpoint_prefix}norm.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, pooling_mask: Tensor) -> Tensor:
        hidden = self.norm(hidden)
        valid_tokens = reshape(pooling_mask, (1, self.sequence_length, 1))
        # Normalize weights before summing so long buckets (up to 4096) cannot overflow FP16.
        token_count = reduce_sum(valid_tokens, dim=1, keepdim=True)
        weights = div(valid_tokens, token_count)
        pooled = reduce_sum(mul(hidden, weights), dim=1, keepdim=False)
        return self.l2_norm(pooled)


class Nemotron3EmbeddingModel(nn.Module):
    """Declare Nemotron 3 Embedding encoder layers and pooling/L2 head as one @program DAG."""

    def __init__(
        self,
        config: Nemotron3EmbeddingCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            (
                Nemotron3EmbeddingLayer(
                    config,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                )
                for _ in range(config.num_hidden_layers)
            ),
            checkpoint=f"{config.checkpoint_prefix}layers",
        )
        self.head = Nemotron3EmbeddingHead(config, sequence_length=sequence_length)

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        attention_mask: Tensor,
        pooling_mask: Tensor,
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        return {"embeds": self.head(hidden, pooling_mask)}
