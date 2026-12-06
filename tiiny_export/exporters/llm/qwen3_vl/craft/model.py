"""Native Qwen3-VL text attention, DeepStack injection and explicit checkpoint parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    FlashAttention,
    Tensor,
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
class Qwen3VLCraftConfig:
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
    mrope_section: tuple[int, int, int]
    tie_word_embeddings: bool
    hidden_act: str = "silu"
    attention_bias: bool = False
    rope_type: str = "default"
    partial_rotary_factor: float = 1.0
    mrope_interleaved: bool = True
    deepstack_layers: int = 3

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Qwen3VLCraftConfig:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        if config.model_type != "qwen3_vl" or config.text_config.model_type != "qwen3_vl_text":
            raise ValueError(f"{model_dir}: expected a qwen3_vl checkpoint")
        text = config.text_config
        rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
        return cls(
            hidden_size=int(text.hidden_size),
            intermediate_size=int(text.intermediate_size),
            num_hidden_layers=int(text.num_hidden_layers),
            num_attention_heads=int(text.num_attention_heads),
            num_key_value_heads=int(text.num_key_value_heads),
            head_dim=int(text.head_dim),
            rms_norm_eps=float(text.rms_norm_eps),
            vocab_size=int(text.vocab_size),
            max_position_embeddings=int(text.max_position_embeddings),
            rope_theta=float(rope.get("rope_theta", getattr(text, "rope_theta", 5000000.0))),
            mrope_section=tuple(rope.get("mrope_section", (24, 20, 20))),
            tie_word_embeddings=bool(
                getattr(config, "tie_word_embeddings", getattr(text, "tie_word_embeddings", False))
            ),
            hidden_act=str(text.hidden_act),
            attention_bias=bool(text.attention_bias),
            rope_type=str(rope.get("rope_type", "default")),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 1.0)),
            mrope_interleaved=bool(rope.get("mrope_interleaved", True)),
            deepstack_layers=len(config.vision_config.deepstack_visual_indexes),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems = []
        if self.hidden_act != "silu" or self.attention_bias:
            problems.append("only SiLU FFN and bias-free attention are described")
        if self.rope_type != "default" or not self.mrope_interleaved or self.partial_rotary_factor != 1.0:
            problems.append("only default interleaved M-RoPE is described")
        if len(self.mrope_section) != 3 or sum(self.mrope_section) != self.head_dim // 2:
            problems.append("mrope_section must partition one half of head_dim")
        if self.head_dim % 64 or self.head_dim < 64:
            problems.append("head_dim must be a positive multiple of 64")
        if self.num_hidden_layers < 3 or self.deepstack_layers != 3:
            problems.append("the runtime ABI requires three DeepStack additions within the decoder")
        if (
            self.num_attention_heads < 1
            or self.num_key_value_heads < 1
            or self.num_attention_heads % self.num_key_value_heads
        ):
            problems.append("query heads must be a multiple of positive KV heads")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be finite and positive")
        for name, value, multiple in (
            ("hidden_size", self.hidden_size, 64),
            ("intermediate_size", self.intermediate_size, 64),
            ("vocab_size", self.vocab_size, 32),
        ):
            if value < multiple or value % multiple:
                problems.append(f"{name} must be a positive multiple of {multiple}")
        if context_length < 64 or context_length % 64:
            problems.append("context_length must be a positive multiple of 64")
        if not sequence_lengths or any(length < 1 or length > context_length for length in sequence_lengths):
            problems.append("sequence lengths must be nonempty and fit the context")
        if len(set(sequence_lengths)) != len(sequence_lengths):
            problems.append("sequence-length buckets must be distinct")
        if problems:
            raise ValueError("unsupported Qwen3-VL Craft export: " + "; ".join(problems))


class Qwen3VLRope(nn.Model):
    def __init__(self, config: Qwen3VLCraftConfig, *, context_length: int, sequence_length: int) -> None:
        from .weights import MropeMask, RopeTable

        self.sequence_length = sequence_length
        self.head_dim = config.head_dim
        self.cos_table = DerivedConstant(
            "model.rotary.cos", (context_length, config.head_dim), "float16", RopeTable(config, context_length, "cos")
        )
        self.sin_table = DerivedConstant(
            "model.rotary.sin", (context_length, config.head_dim), "float16", RopeTable(config, context_length, "sin")
        )
        self.time_mask = DerivedConstant("model.rotary.time_mask", (config.head_dim,), "float16", MropeMask(config, 0))
        self.height_mask = DerivedConstant(
            "model.rotary.height_mask", (config.head_dim,), "float16", MropeMask(config, 1)
        )
        self.width_mask = DerivedConstant(
            "model.rotary.width_mask", (config.head_dim,), "float16", MropeMask(config, 2)
        )

    @component(checkpoint="")
    def forward(self, time_ids: Tensor, height_ids: Tensor, width_ids: Tensor) -> tuple[Tensor, Tensor]:
        shape = (1, 1, self.sequence_length, self.head_dim)
        time_mask = reshape(self.time_mask.value(), (1, 1, 1, self.head_dim))
        height_mask = reshape(self.height_mask.value(), (1, 1, 1, self.head_dim))
        width_mask = reshape(self.width_mask.value(), (1, 1, 1, self.head_dim))
        cos, sin = self.cos_table.value(), self.sin_table.value()
        cos = add(
            add(
                mul(reshape(gather(cos, time_ids, dim=0), shape), time_mask),
                mul(reshape(gather(cos, height_ids, dim=0), shape), height_mask),
            ),
            mul(reshape(gather(cos, width_ids, dim=0), shape), width_mask),
        )
        sin = add(
            add(
                mul(reshape(gather(sin, time_ids, dim=0), shape), time_mask),
                mul(reshape(gather(sin, height_ids, dim=0), shape), height_mask),
            ),
            mul(reshape(gather(sin, width_ids, dim=0), shape), width_mask),
        )
        return cos, sin


class Qwen3VLAttention(nn.Module):
    def __init__(self, config: Qwen3VLCraftConfig, *, sequence_length: int, bits: int, qkvp_bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads, self.num_kv_heads, self.head_dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        sequence, heads, kv_heads, head = self.sequence_length, self.num_heads, self.num_kv_heads, self.head_dim
        query = transpose(self.q_norm(reshape(self.q_proj(hidden), (1, sequence, heads, head))), (0, 2, 1, 3))
        key = transpose(self.k_norm(reshape(self.k_proj(hidden), (1, sequence, kv_heads, head))), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, sequence, kv_heads, head)), (0, 2, 1, 3))
        key = self.cache(self.rope(key, cos, sin), ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)
        result = self.attention(
            self.rope(query, cos, sin), key, value, past_seq_length=valid, current_input_length=current
        )
        return self.o_proj(reshape(transpose(result, (0, 2, 1, 3)), (1, sequence, heads * head)))


class Qwen3VLMLP(nn.Module):
    def __init__(self, config: Qwen3VLCraftConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Qwen3VLDecoderLayer(nn.Model):
    def __init__(
        self, config: Qwen3VLCraftConfig, *, sequence_length: int, attention_bits: int, ffn_bits: int, qkvp_bits: int
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3VLAttention(
            config, sequence_length=sequence_length, bits=attention_bits, qkvp_bits=qkvp_bits
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3VLMLP(config, bits=ffn_bits)

    @component
    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), valid, current, cos, sin, ports))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class Qwen3VLDeepStack(nn.Model):
    @component(checkpoint="")
    def forward(self, hidden: Tensor, visual: Tensor) -> Tensor:
        return add(hidden, visual)


class Qwen3VLHead(nn.Model):
    def __init__(self, config: Qwen3VLCraftConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.language_model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    "model.language_model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
                    absolute=True,
                ),
            }
        )

    @component(checkpoint="", logical="")
    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        return self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))


class Qwen3VLModel(nn.Module):
    """Declare Qwen3-VL M-RoPE, decoder layers, DeepStack, and head as one @program DAG."""

    def __init__(
        self,
        config: Qwen3VLCraftConfig,
        *,
        context_length: int,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        qkvp_bits: int,
    ) -> None:
        self.rope = Qwen3VLRope(config, context_length=context_length, sequence_length=sequence_length)
        self.layers = nn.ModuleList(
            (
                Qwen3VLDecoderLayer(
                    config,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                )
                for _ in range(config.num_hidden_layers)
            ),
            checkpoint="model.language_model.layers",
        )
        self.deepstack = Qwen3VLDeepStack()
        self.head = Qwen3VLHead(config, bits=head_bits)

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        time_position_ids: Tensor,
        height_position_ids: Tensor,
        width_position_ids: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        deepstack_image_embeds_0: Tensor,
        deepstack_image_embeds_1: Tensor,
        deepstack_image_embeds_2: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
    ) -> dict[str, Tensor]:
        cos, sin = self.rope(time_position_ids, height_position_ids, width_position_ids)
        visual = (deepstack_image_embeds_0, deepstack_image_embeds_1, deepstack_image_embeds_2)
        hidden = inputs_embeds
        for index, (layer, cache) in enumerate(zip(self.layers, caches, strict=True)):
            hidden = layer(hidden, past_seq_length, current_input_length, cos, sin, cache)
            if index < 3:
                hidden = self.deepstack(hidden, visual[index])
        return {"logits": self.head(hidden, current_input_length)}
