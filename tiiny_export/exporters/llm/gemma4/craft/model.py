"""Gemma4 decoder declarations with heterogeneous attention and logical expert bindings."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    GroupMatMul,
    MaskedAdd,
    RMSNorm,
    Softmax,
    Tensor,
    TensorTransform,
    add,
    component,
    constant,
    div,
    gather,
    gelu,
    mul,
    nn,
    program,
    reshape,
    softmax,
    sub,
    tanh,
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
    attention_mask: T


@dataclass(frozen=True)
class LayerConfig:
    kind: str
    head_dim: int
    num_key_value_heads: int
    rope_theta: float
    rotary_factor: float
    rope_factor: float
    rope_type: str


@dataclass(frozen=True)
class Gemma4CraftConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    rms_norm_eps: float
    sliding_window: int
    final_logit_softcapping: float | None
    attention_k_eq_v: bool
    enable_moe_block: bool
    num_experts: int
    top_k_experts: int
    moe_intermediate_size: int
    layers: tuple[LayerConfig, ...]
    checkpoint_prefix: str
    head_source: str
    hidden_activation: str = "gelu_pytorch_tanh"
    attention_bias: bool = False
    num_kv_shared_layers: int = 0
    hidden_size_per_layer_input: int = 0
    bidirectional_attention: str | None = None

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Gemma4CraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        text = raw.get("text_config", raw)
        if text.get("model_type") not in ("gemma4_text", "gemma4_unified_text"):
            raise ValueError("Gemma4 Craft requires a gemma4_text or gemma4_unified_text config")
        count = int(text["num_hidden_layers"])
        types = text.get("layer_types") or [
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(count)
        ]
        prefix = "model.language_model" if "text_config" in raw else "model"
        tied = raw.get("tie_word_embeddings", text.get("tie_word_embeddings", True))
        k_eq_v = bool(text.get("attention_k_eq_v", False))
        overrides = text.get("per_layer_config") or {}
        layers = []
        for index, kind in enumerate(types):
            full = kind == "full_attention"
            override = overrides.get(str(index), overrides.get(index, overrides.get(kind, {})))
            if not isinstance(override, dict):
                raise ValueError("per_layer_config entries must be objects")
            rope = (text.get("rope_parameters") or {}).get(kind) or {
                "rope_theta": 1000000 if full else 10000,
                "rope_type": "proportional" if full else "default",
                "partial_rotary_factor": 0.25 if full else 1.0,
            }
            heads = text.get("num_global_key_value_heads") if full and k_eq_v else None
            layers.append(
                LayerConfig(
                    kind,
                    int(
                        override.get(
                            "head_dim", text.get("global_head_dim", 512) if full else text.get("head_dim", 256)
                        )
                    ),
                    int(override.get("num_key_value_heads", heads or text["num_key_value_heads"])),
                    float(rope["rope_theta"]),
                    float(rope.get("partial_rotary_factor", 1.0)),
                    float(rope.get("factor", 1.0)),
                    str(rope["rope_type"]),
                )
            )
        return cls(
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=count,
            num_attention_heads=int(text["num_attention_heads"]),
            vocab_size=int(text["vocab_size"]),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            sliding_window=int(text.get("sliding_window", 1024)),
            final_logit_softcapping=text.get("final_logit_softcapping"),
            attention_k_eq_v=k_eq_v,
            enable_moe_block=bool(text.get("enable_moe_block", False)),
            num_experts=int(text.get("num_experts") or 0),
            top_k_experts=int(text.get("top_k_experts") or 0),
            moe_intermediate_size=int(text.get("moe_intermediate_size") or 0),
            layers=tuple(layers),
            checkpoint_prefix=prefix,
            head_source=f"{prefix}.embed_tokens.weight" if tied else "lm_head.weight",
            hidden_activation=str(text.get("hidden_activation", "gelu_pytorch_tanh")),
            attention_bias=bool(text.get("attention_bias", False)),
            num_kv_shared_layers=int(text.get("num_kv_shared_layers", 0)),
            hidden_size_per_layer_input=int(text.get("hidden_size_per_layer_input", 0)),
            bidirectional_attention=text.get("use_bidirectional_attention"),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        errors = []
        if self.hidden_activation != "gelu_pytorch_tanh" or self.attention_bias:
            errors.append("only bias-free GELU-tanh Gemma4 is described")
        if self.num_kv_shared_layers or self.hidden_size_per_layer_input:
            errors.append("shared-KV and per-layer-input Gemma4-E requires its own exporter")
        if self.bidirectional_attention == "all":
            errors.append("bidirectional-all attention requires another mask ABI")
        if len(self.layers) != self.num_hidden_layers or not self.layers:
            errors.append("one attention declaration is required per decoder layer")
        for name in ("hidden_size", "intermediate_size"):
            if getattr(self, name) < 64 or getattr(self, name) % 64:
                errors.append(f"{name} must be a positive multiple of 64")
        if self.vocab_size < 1 or self.num_attention_heads < 1:
            errors.append("vocabulary and attention head counts must be positive")
        for layer in self.layers:
            if layer.kind not in ("sliding_attention", "full_attention"):
                errors.append("unknown attention layer type")
            if layer.head_dim < 64 or layer.head_dim % 64 or layer.num_key_value_heads < 1:
                errors.append("attention widths must be multiples of 64 and KV head counts positive")
            elif self.num_attention_heads % layer.num_key_value_heads:
                errors.append("KV heads must divide query heads")
            if layer.rope_type not in ("default", "proportional"):
                errors.append("only default/proportional static RoPE is described")
            if not 0 < layer.rotary_factor <= 1 or not math.isfinite(layer.rope_theta) or layer.rope_theta <= 0:
                errors.append("invalid RoPE theta or rotary factor")
            if not math.isfinite(layer.rope_factor) or layer.rope_factor <= 0:
                errors.append("RoPE factor must be finite and positive")
        if self.enable_moe_block and (
            self.num_experts < 32
            or self.num_experts % 32
            or not 1 <= self.top_k_experts <= self.num_experts
            or self.moe_intermediate_size < 64
            or self.moe_intermediate_size % 64
        ):
            errors.append("MoE requires experts multiple32, intermediate multiple64 and legal top-k")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            errors.append("rms_norm_eps must be finite and positive")
        if self.final_logit_softcapping is not None and (
            not math.isfinite(self.final_logit_softcapping) or self.final_logit_softcapping <= 0
        ):
            errors.append("logit softcap must be finite and positive")
        if self.sliding_window < 1 or context_length < 64 or context_length % 64:
            errors.append("window must be positive and context a positive multiple of 64")
        if not sequence_lengths or any(
            s < 1 or s > context_length or self.sliding_window + s - 1 > context_length for s in sequence_lengths
        ):
            errors.append("each bucket and sliding window + bucket - 1 must fit the physical cache context")
        if errors:
            raise ValueError("unsupported Gemma4 Craft export: " + "; ".join(errors))


class UnscaledNorm(nn.Module):
    def __init__(self, width, eps):
        from .weights import Ones

        self.norm = RMSNorm(width, eps)
        self.ones = DerivedConstant(f"gemma4.ones.{width}", (width,), "float16", Ones(width))

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden, self.ones.value())


class Gemma4Attention(nn.Module):
    def __init__(self, config, layer, *, sequence_length, context_length, bits, qkvp_bits):
        from .weights import RopeTable

        self.config, self.layer, self.sequence_length = config, layer, sequence_length
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * layer.head_dim, bias=False, bits=bits)
        self.k_proj = nn.Linear(config.hidden_size, layer.num_key_value_heads * layer.head_dim, bias=False, bits=bits)
        self.k_eq_v = config.attention_k_eq_v and layer.kind == "full_attention"
        if not self.k_eq_v:
            self.v_proj = nn.Linear(
                config.hidden_size, layer.num_key_value_heads * layer.head_dim, bias=False, bits=bits
            )
        self.o_proj = nn.Linear(config.num_attention_heads * layer.head_dim, config.hidden_size, bias=False, bits=bits)
        self.q_norm = nn.RMSNorm(layer.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(layer.head_dim, eps=config.rms_norm_eps)
        self.v_norm = UnscaledNorm(layer.head_dim, config.rms_norm_eps)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(
            axis=2,
            need_align=True,
            write_back=True,
            max_attention_length=config.sliding_window if layer.kind == "sliding_attention" else 0,
        )
        self.attention = FlashAttention(
            num_heads=config.num_attention_heads,
            num_kv_heads=layer.num_key_value_heads,
            scale=1.0,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )
        for part in ("cos", "sin"):
            setattr(
                self,
                f"{part}_table",
                DerivedConstant(
                    f"gemma4.rotary.{layer.kind}.{layer.head_dim}.{part}",
                    (context_length, layer.head_dim),
                    "float16",
                    RopeTable(layer, context_length, part),
                ),
            )

    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        cfg, layer, seq = self.config, self.layer, self.sequence_length
        query = self.q_norm(reshape(self.q_proj(hidden), (1, seq, cfg.num_attention_heads, layer.head_dim)))
        projected_key = self.k_proj(hidden)
        key = reshape(projected_key, (1, seq, layer.num_key_value_heads, layer.head_dim))
        value = (
            key if self.k_eq_v else reshape(self.v_proj(hidden), (1, seq, layer.num_key_value_heads, layer.head_dim))
        )
        query, key = transpose(query, (0, 2, 1, 3)), transpose(self.k_norm(key), (0, 2, 1, 3))
        value = transpose(self.v_norm(value), (0, 2, 1, 3))
        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, layer.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, layer.head_dim))
        query, key = self.rope(query, cos, sin), self.rope(key, cos, sin)
        key = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        value = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        if layer.kind == "sliding_attention":
            scores = GroupMatMul(cfg.num_attention_heads // layer.num_key_value_heads)(
                query, transpose(key, (0, 1, 3, 2))
            )
            probabilities = Softmax(dim=-1)(MaskedAdd()(scores, shared.attention_mask))
            context = GroupMatMul(cfg.num_attention_heads // layer.num_key_value_heads)(probabilities, value)
        else:
            context = self.attention(
                query, key, value, past_seq_length=shared.valid, current_input_length=shared.current
            )
        return self.o_proj(
            reshape(transpose(context, (0, 2, 1, 3)), (1, seq, cfg.num_attention_heads * layer.head_dim))
        )


class Gemma4MLP(nn.Module):
    def __init__(self, config, *, bits):
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(gelu(self.gate_proj(hidden), approximate=True), self.up_proj(hidden)))


class Gemma4Router(nn.Module):
    def __init__(self, config, *, bits):
        self.norm = UnscaledNorm(config.hidden_size, config.rms_norm_eps)
        self.scale = nn.Parameter((config.hidden_size,))
        self.root_size = config.hidden_size**-0.5
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return softmax(self.proj(mul(self.norm(hidden), mul(constant(self.scale.value()), self.root_size))), dim=-1)


class Gemma4DecoderLayer(nn.Model):
    def __init__(self, config, index, *, sequence_length, context_length, precision):
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Gemma4Attention(
            config,
            config.layers[index],
            sequence_length=sequence_length,
            context_length=context_length,
            bits=precision.attention_weights,
            qkvp_bits=precision.attention_qkvp,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Gemma4MLP(config, bits=precision.ffn_weights)
        self.layer_scalar = nn.Parameter((1,))
        self.moe = config.enable_moe_block
        if self.moe:
            self.router = Gemma4Router(config, bits=precision.moe_weights)
            self.experts = nn.MoE(
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts,
                config.top_k_experts,
                bits=precision.moe_weights,
                activation_type="gelu_tanh",
                expert_scale=True,
            )
            self.pre_feedforward_layernorm_2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_feedforward_layernorm_1 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_feedforward_layernorm_2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.set_checkpoint_bindings(
                {
                    f"experts.{projection}.weight": CheckpointBinding(
                        "experts.gate_up_proj",
                        (
                            TensorTransform(
                                "reshape", (config.num_experts, 2, config.moe_intermediate_size, config.hidden_size)
                            ),
                            TensorTransform.take(axis=1, indices=(int(projection == "up"),)),
                            TensorTransform(
                                "reshape", (config.num_experts, config.moe_intermediate_size, config.hidden_size)
                            ),
                        ),
                    )
                    for projection in ("gate", "up")
                }
                | {
                    "experts.down.weight": CheckpointBinding("experts.down_proj"),
                    "experts.scale": CheckpointBinding("router.per_expert_scale"),
                }
            )

    @component
    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        attended = add(
            hidden, self.post_attention_layernorm(self.self_attn(self.input_layernorm(hidden), ports, shared))
        )
        value = self.mlp(self.pre_feedforward_layernorm(attended))
        if self.moe:
            dense = self.post_feedforward_layernorm_1(value)
            routed = self.experts(self.pre_feedforward_layernorm_2(attended), self.router(attended))
            value = add(dense, self.post_feedforward_layernorm_2(routed))
        return mul(add(attended, self.post_feedforward_layernorm(value)), constant(self.layer_scalar.value()))


class Gemma4Head(nn.Model):
    def __init__(self, config, *, bits):
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.cap = config.final_logit_softcapping
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(f"{config.checkpoint_prefix}.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(config.head_source, absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, shared: SharedPorts[Tensor]) -> Tensor:
        logits = self.lm_head(self.norm(gather(hidden, sub(shared.current, 1), dim=1)))
        return logits if self.cap is None else mul(tanh(div(logits, self.cap)), self.cap)


class Gemma4Model(nn.Module):
    def __init__(self, config, *, sequence_length, context_length, precision):
        self.layers = nn.ModuleList(
            (
                Gemma4DecoderLayer(
                    config, index, sequence_length=sequence_length, context_length=context_length, precision=precision
                )
                for index in range(config.num_hidden_layers)
            ),
            checkpoint=f"{config.checkpoint_prefix}.layers",
        )
        self.head = Gemma4Head(config, bits=precision.head_weights)

    @program
    def forward(self, hidden: Tensor, caches: tuple[CachePorts[Tensor], ...], shared: SharedPorts[Tensor]) -> Tensor:
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return self.head(hidden, shared)
