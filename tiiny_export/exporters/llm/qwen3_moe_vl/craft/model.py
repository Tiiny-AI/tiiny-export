"""Native Qwen3-MoE-VL text attention, DeepStack injection and explicit checkpoint parameters."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    FlashAttention,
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
class Qwen3MoEVLCraftConfig:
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
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    hidden_act: str = "silu"
    attention_bias: bool = False
    rope_type: str = "default"
    partial_rotary_factor: float = 1.0
    mrope_interleaved: bool = True
    deepstack_layers: int = 3
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    norm_topk_prob: bool = True
    expert_weight_layout: str = "out_in"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Qwen3MoEVLCraftConfig:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        if config.model_type != "qwen3_vl_moe" or config.text_config.model_type != "qwen3_vl_moe_text":
            raise ValueError(f"{model_dir}: expected a qwen3_vl_moe checkpoint")
        text = config.text_config
        rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
        root = Path(model_dir)
        index = root / "model.safetensors.index.json"
        layout = "out_in"
        if index.is_file() or (root / "model.safetensors").is_file():
            from safetensors import safe_open

            weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else {}
            shapes = []
            for projection in ("gate_up_proj", "down_proj"):
                source = f"model.language_model.layers.0.mlp.experts.{projection}"
                path = root / weight_map.get(source, "model.safetensors")
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    shapes.append(tuple(handle.get_slice(source).get_shape()))
            experts, hidden, width = text.num_experts, text.hidden_size, text.moe_intermediate_size
            layouts = {
                ((experts, hidden, 2 * width), (experts, width, hidden)): "in_out",
                ((experts, 2 * width, hidden), (experts, hidden, width)): "out_in",
            }
            if tuple(shapes) not in layouts:
                raise ValueError(f"unsupported Qwen3-MoE-VL expert checkpoint shapes: {shapes}")
            layout = layouts[tuple(shapes)]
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
            moe_intermediate_size=int(text.moe_intermediate_size),
            num_experts=int(text.num_experts),
            num_experts_per_tok=int(text.num_experts_per_tok),
            decoder_sparse_step=int(getattr(text, "decoder_sparse_step", 1)),
            mlp_only_layers=tuple(getattr(text, "mlp_only_layers", None) or ()),
            norm_topk_prob=bool(getattr(text, "norm_topk_prob", True)),
            expert_weight_layout=layout,
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems = []
        if self.expert_weight_layout not in ("in_out", "out_in"):
            problems.append("expert_weight_layout must describe in_out or out_in checkpoint tensors")
        if self.num_experts < 32 or self.num_experts % 32:
            problems.append("num_experts must be a positive multiple of 32")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            problems.append("num_experts_per_tok must fit the expert count")
        if self.moe_intermediate_size < 64 or self.moe_intermediate_size % 64:
            problems.append("moe_intermediate_size must be a positive multiple of 64")
        if self.decoder_sparse_step != 1 or self.mlp_only_layers:
            problems.append("the graph describes a sparse FFN at every decoder layer")
        if not self.norm_topk_prob:
            problems.append("the source router requires normalized selected expert probabilities")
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
            raise ValueError("unsupported Qwen3-MoE-VL Craft export: " + "; ".join(problems))


class Qwen3MoEVLRope(nn.Model):
    def __init__(self, config: Qwen3MoEVLCraftConfig, *, context_length: int, sequence_length: int) -> None:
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


class Qwen3MoEVLAttention(nn.Module):
    def __init__(self, config: Qwen3MoEVLCraftConfig, *, sequence_length: int, bits: int, qkvp_bits: int) -> None:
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


class Qwen3MoEVLMLP(nn.Module):
    def __init__(self, config: Qwen3MoEVLCraftConfig, *, bits: int) -> None:
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bits=bits, bias=False)
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            bits=bits,
            normalize_routing_weights=True,
        )
        experts, width, hidden = config.num_experts, config.moe_intermediate_size, config.hidden_size
        # Original checkpoints use [expert, in, out]; HF save_pretrained uses [expert, out, in].
        checkpoint_axes = (TensorTransform.transpose(0, 2, 1),) if config.expert_weight_layout == "in_out" else ()
        self.experts.set_checkpoint_bindings(
            {
                "gate.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=checkpoint_axes + (
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=0, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "up.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=checkpoint_axes + (
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=1, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "down.weight": CheckpointBinding("down_proj", transforms=checkpoint_axes),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.experts(hidden, softmax(self.gate(hidden), dim=-1))


class Qwen3MoEVLDecoderLayer(nn.Model):
    def __init__(
        self, config: Qwen3MoEVLCraftConfig, *, sequence_length: int, attention_bits: int, ffn_bits: int, qkvp_bits: int
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3MoEVLAttention(
            config, sequence_length=sequence_length, bits=attention_bits, qkvp_bits=qkvp_bits
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MoEVLMLP(config, bits=ffn_bits)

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


class Qwen3MoEVLDeepStack(nn.Model):
    def forward(self, hidden: Tensor, visual: Tensor) -> Tensor:
        return add(hidden, visual)


class Qwen3MoEVLHead(nn.Model):
    def __init__(self, config: Qwen3MoEVLCraftConfig, *, bits: int) -> None:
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

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        return self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))
