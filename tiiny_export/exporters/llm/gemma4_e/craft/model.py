# Upstream computation reference (Apache-2.0):
# Copyright 2026 the HuggingFace Team. All rights reserved.
# https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/gemma4/modeling_gemma4.py
# Adapted for Craft declarations, parameter binding, PLE and explicit shared-KV stages.
# See exporters/llm/THIRD_PARTY_NOTICES.txt for provenance and scope.

"""Gemma4-E PLE, KV producers and query-only shared decoder declarations."""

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
    GroupMatMul,
    MaskedAdd,
    MaskedSoftmax,
    RMSNorm,
    Softmax,
    Tensor,
    add,
    constant,
    div,
    gather,
    gelu,
    mul,
    nn,
    reshape,
    slice_tensor,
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
class LayerConfig:
    kind: str
    head_dim: int
    num_key_value_heads: int
    rope_theta: float
    rotary_factor: float
    rope_factor: float
    rope_type: str


@dataclass(frozen=True)
class Gemma4ECraftConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    rms_norm_eps: float
    sliding_window: int
    final_logit_softcapping: float | None
    attention_k_eq_v: bool
    num_kv_shared_layers: int
    hidden_size_per_layer_input: int
    vocab_size_per_layer_input: int
    use_double_wide_mlp: bool
    layers: tuple[LayerConfig, ...]
    checkpoint_prefix: str
    head_source: str
    hidden_activation: str = "gelu_pytorch_tanh"
    attention_bias: bool = False
    bidirectional_attention: str | None = None
    enable_moe_block: bool = False

    @property
    def first_shared_layer(self):
        return self.num_hidden_layers - self.num_kv_shared_layers

    @property
    def kv_source_layers(self):
        return {
            kind: max(i for i in range(self.first_shared_layer) if self.layers[i].kind == kind)
            for kind in {layer.kind for layer in self.layers[self.first_shared_layer :]}
        }

    @classmethod
    def from_model_dir(cls, model_dir: str | Path):
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        text = raw.get("text_config", raw)
        if text.get("model_type") != "gemma4_text":
            raise ValueError("Gemma4-E requires a gemma4_text configuration")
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
                    float(rope.get("partial_rotary_factor", 1)),
                    float(rope.get("factor", 1)),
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
            sliding_window=int(text.get("sliding_window", 512)),
            final_logit_softcapping=text.get("final_logit_softcapping"),
            attention_k_eq_v=k_eq_v,
            num_kv_shared_layers=int(text.get("num_kv_shared_layers", 0)),
            hidden_size_per_layer_input=int(text.get("hidden_size_per_layer_input", 0)),
            vocab_size_per_layer_input=int(text.get("vocab_size_per_layer_input", text["vocab_size"])),
            use_double_wide_mlp=bool(text.get("use_double_wide_mlp", False)),
            layers=tuple(layers),
            checkpoint_prefix=prefix,
            head_source=f"{prefix}.embed_tokens.weight" if tied else "lm_head.weight",
            hidden_activation=str(text.get("hidden_activation", "gelu_pytorch_tanh")),
            attention_bias=bool(text.get("attention_bias", False)),
            bidirectional_attention=text.get("use_bidirectional_attention"),
            enable_moe_block=bool(text.get("enable_moe_block", False)),
        )

    def validate(self, *, context_length, sequence_lengths):
        errors = []
        if self.hidden_activation != "gelu_pytorch_tanh" or self.attention_bias or self.enable_moe_block:
            errors.append("only bias-free dense GELU-tanh Gemma4-E is described")
        if not 0 < self.num_kv_shared_layers < self.num_hidden_layers:
            errors.append("Gemma4-E requires both KV producer and trailing shared layers")
        if len(self.layers) != self.num_hidden_layers or not self.layers:
            errors.append("one attention declaration is required per decoder layer")
        if self.bidirectional_attention == "all":
            errors.append("bidirectional-all attention needs another mask ABI")
        if self.vocab_size < 1 or self.vocab_size_per_layer_input != self.vocab_size:
            errors.append("the PLE table must cover the token vocabulary")
        for name in ("hidden_size", "intermediate_size", "hidden_size_per_layer_input"):
            if getattr(self, name) < 64 or getattr(self, name) % 64:
                errors.append(f"{name} must be a positive multiple of 64")
        for layer in self.layers:
            if layer.kind not in ("sliding_attention", "full_attention"):
                errors.append("unknown attention layer type")
            if layer.head_dim < 64 or layer.head_dim % 64 or layer.num_key_value_heads < 1:
                errors.append("head widths must be multiples64 and KV head counts positive")
            elif self.num_attention_heads < 1 or self.num_attention_heads % layer.num_key_value_heads:
                errors.append("KV heads must divide query heads")
            if layer.rope_type not in ("default", "proportional") or not 0 < layer.rotary_factor <= 1:
                errors.append("only default/proportional static RoPE is described")
            if any(not math.isfinite(value) or value <= 0 for value in (layer.rope_theta, layer.rope_factor)):
                errors.append("RoPE theta/factor must be finite and positive")
        if 0 < self.first_shared_layer < len(self.layers):
            previous = {layer.kind for layer in self.layers[: self.first_shared_layer]}
            if any(layer.kind not in previous for layer in self.layers[self.first_shared_layer :]):
                errors.append("each shared layer type requires an earlier KV producer")
            else:
                for layer in self.layers[self.first_shared_layer :]:
                    source = self.layers[self.kv_source_layers[layer.kind]]
                    if (layer.head_dim, layer.num_key_value_heads) != (source.head_dim, source.num_key_value_heads):
                        errors.append("shared layers must use their producer's KV geometry")
        if self.sliding_window < 1 or context_length < 64 or context_length % 64:
            errors.append("window must be positive and context a positive multiple64")
        if not sequence_lengths or any(
            s < 1 or s > context_length or self.sliding_window + s - 1 > context_length for s in sequence_lengths
        ):
            errors.append("buckets and window+bucket-1 must fit the physical context")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            errors.append("rms_norm_eps must be finite and positive")
        if self.final_logit_softcapping is not None and (
            not math.isfinite(self.final_logit_softcapping) or self.final_logit_softcapping <= 0
        ):
            errors.append("logit softcap must be finite and positive")
        if errors:
            raise ValueError("unsupported Gemma4-E Craft export: " + "; ".join(errors))


class UnscaledNorm(nn.Module):
    def __init__(self, width, eps):
        from .weights import Ones

        self.norm = RMSNorm(width, eps)
        self.ones = DerivedConstant(f"gemma4_e.ones.{width}", (width,), "float16", Ones(width))

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden, self.ones.value())


class Gemma4EPLE(nn.Model):
    def __init__(self, config, *, sequence_length, bits):
        self.sequence_length, self.config = sequence_length, config
        self.per_layer_model_projection = nn.Linear(
            config.hidden_size, config.num_hidden_layers * config.hidden_size_per_layer_input, bias=False, bits=bits
        )
        self.per_layer_projection_norm = nn.RMSNorm(config.hidden_size_per_layer_input, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, embeddings: Tensor) -> Tensor:
        cfg = self.config
        projection = mul(self.per_layer_model_projection(hidden), cfg.hidden_size**-0.5)
        projection = reshape(
            projection, (1, self.sequence_length, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
        )
        return mul(add(self.per_layer_projection_norm(projection), embeddings), 2**-0.5)


class Gemma4EPLESelect(nn.Model):
    def __init__(self, index, sequence_length, width):
        self.index, self.sequence_length, self.width = index, sequence_length, width

    def forward(self, embeddings: Tensor) -> Tensor:
        return reshape(slice_tensor(embeddings, 2, self.index, self.index + 1), (1, self.sequence_length, self.width))


class Gemma4EAttention(nn.Module):
    def __init__(self, config, layer, *, shared, sequence_length, context_length, bits):
        from .weights import RopeTable

        self.config, self.layer, self.shared, self.sequence_length = config, layer, shared, sequence_length
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * layer.head_dim, bias=False, bits=bits)
        self.o_proj = nn.Linear(config.num_attention_heads * layer.head_dim, config.hidden_size, bias=False, bits=bits)
        self.q_norm = nn.RMSNorm(layer.head_dim, eps=config.rms_norm_eps)
        self.k_eq_v = config.attention_k_eq_v and layer.kind == "full_attention"
        if not shared:
            self.k_proj = nn.Linear(
                config.hidden_size, layer.num_key_value_heads * layer.head_dim, bias=False, bits=bits
            )
            if not self.k_eq_v:
                self.v_proj = nn.Linear(
                    config.hidden_size, layer.num_key_value_heads * layer.head_dim, bias=False, bits=bits
                )
            self.k_norm = nn.RMSNorm(layer.head_dim, eps=config.rms_norm_eps)
            self.v_norm = UnscaledNorm(layer.head_dim, config.rms_norm_eps)
            self.cache = nn.KVCache(
                axis=2,
                need_align=True,
                write_back=True,
                max_attention_length=config.sliding_window if layer.kind == "sliding_attention" else 0,
            )
        self.rope = nn.RoPE()
        for part in ("cos", "sin"):
            setattr(
                self,
                f"{part}_table",
                DerivedConstant(
                    f"gemma4_e.rotary.{layer.kind}.{layer.head_dim}.{part}",
                    (context_length, layer.head_dim),
                    "float16",
                    RopeTable(layer, context_length, part),
                ),
            )

    def forward(
        self, hidden: Tensor, key: Tensor, value: Tensor, valid: Tensor, current: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        cfg, layer, seq = self.config, self.layer, self.sequence_length
        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), valid), (1, 1, seq, layer.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), valid), (1, 1, seq, layer.head_dim))
        query = reshape(self.q_proj(hidden), (1, seq, cfg.num_attention_heads, layer.head_dim))
        query = self.rope(transpose(self.q_norm(query), (0, 2, 1, 3)), cos, sin)
        if not self.shared:
            projected_key = reshape(self.k_proj(hidden), (1, seq, layer.num_key_value_heads, layer.head_dim))
            projected_value = (
                projected_key
                if self.k_eq_v
                else reshape(self.v_proj(hidden), (1, seq, layer.num_key_value_heads, layer.head_dim))
            )
            new_key = self.rope(transpose(self.k_norm(projected_key), (0, 2, 1, 3)), cos, sin)
            new_value = transpose(self.v_norm(projected_value), (0, 2, 1, 3))
            key = self.cache(new_key, key, valid_length=valid, current_length=current)
            value = self.cache(new_value, value, valid_length=valid, current_length=current)
        groups = cfg.num_attention_heads // layer.num_key_value_heads
        scores = GroupMatMul(groups)(query, transpose(key, (0, 1, 3, 2)))
        probabilities = (
            Softmax(dim=-1)(MaskedAdd()(scores, mask))
            if layer.kind == "sliding_attention"
            else MaskedSoftmax(dim=-1)(scores, valid)
        )
        context = GroupMatMul(groups)(probabilities, value)
        output = self.o_proj(
            reshape(transpose(context, (0, 2, 1, 3)), (1, seq, cfg.num_attention_heads * layer.head_dim))
        )
        return output, key, value


class Gemma4EMLP(nn.Module):
    def __init__(self, config, *, wide, bits):
        size = config.intermediate_size * (2 if wide else 1)
        self.gate_proj = nn.Linear(config.hidden_size, size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, size, bits=bits, bias=False)
        self.down_proj = nn.Linear(size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(gelu(self.gate_proj(hidden), approximate=True), self.up_proj(hidden)))


class Gemma4EDecoder(nn.Model):
    def __init__(self, config, layer, *, shared, sequence_length, context_length, precision):
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Gemma4EAttention(
            config,
            layer,
            shared=shared,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=precision.attention_weights,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Gemma4EMLP(config, wide=shared and config.use_double_wide_mlp, bits=precision.ffn_weights)
        self.per_layer_input_gate = nn.Linear(
            config.hidden_size, config.hidden_size_per_layer_input, bits=precision.ffn_weights, bias=False
        )
        self.per_layer_projection = nn.Linear(
            config.hidden_size_per_layer_input, config.hidden_size, bits=precision.ffn_weights, bias=False
        )
        self.post_per_layer_input_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layer_scalar = nn.Parameter((1,))

    def compute(
        self, hidden: Tensor, ple: Tensor, key: Tensor, value: Tensor, valid: Tensor, current: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        attended, key, value = self.self_attn(self.input_layernorm(hidden), key, value, valid, current, mask)
        hidden = add(hidden, self.post_attention_layernorm(attended))
        hidden = add(hidden, self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(hidden))))
        gated = mul(gelu(self.per_layer_input_gate(hidden), approximate=True), ple)
        hidden = add(hidden, self.post_per_layer_input_norm(self.per_layer_projection(gated)))
        return mul(hidden, constant(self.layer_scalar.value())), key, value


class Gemma4EProducer(Gemma4EDecoder):
    def forward(
        self, hidden: Tensor, ple: Tensor, valid: Tensor, current: Tensor, mask: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        return self.compute(hidden, ple, ports.key, ports.value, valid, current, mask)[0]


class Gemma4EPublisher(Gemma4EDecoder):
    def forward(
        self, hidden: Tensor, ple: Tensor, valid: Tensor, current: Tensor, mask: Tensor, ports: CachePorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.compute(hidden, ple, ports.key, ports.value, valid, current, mask)


class Gemma4EConsumer(Gemma4EDecoder):
    def forward(self, hidden: Tensor, ple: Tensor, key: Tensor, value: Tensor, valid: Tensor, mask: Tensor) -> Tensor:
        return self.compute(hidden, ple, key, value, valid, None, mask)[0]


class Gemma4EHead(nn.Model):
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

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        logits = self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))
        return logits if self.cap is None else mul(tanh(div(logits, self.cap)), self.cap)


class Gemma4EFullProducer(Gemma4EDecoder):
    def forward(self, hidden: Tensor, ple: Tensor, valid: Tensor, current: Tensor, ports: CachePorts[Tensor]) -> Tensor:
        return self.compute(hidden, ple, ports.key, ports.value, valid, current, None)[0]


class Gemma4EFullPublisher(Gemma4EDecoder):
    def forward(
        self, hidden: Tensor, ple: Tensor, valid: Tensor, current: Tensor, ports: CachePorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.compute(hidden, ple, ports.key, ports.value, valid, current, None)


class Gemma4EFullConsumer(Gemma4EDecoder):
    def forward(self, hidden: Tensor, ple: Tensor, key: Tensor, value: Tensor, valid: Tensor) -> Tensor:
        return self.compute(hidden, ple, key, value, valid, None, None)[0]
