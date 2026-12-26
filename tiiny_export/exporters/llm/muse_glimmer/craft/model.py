"""Muse Glimmer decoder. Only local layers rotate Q/K. Global layers use NoPE."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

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
    argmax,
    gather,
    mul,
    nn,
    reshape,
    sigmoid,
    silu,
    sub,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft import CachePorts, QuantPrecision

from .weights import Ones, RopeTable


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    sliding_window: int
    max_position_embeddings: int
    theta: float
    rms_norm_eps: float
    post_norm_eps: float
    qk_scale_factor: float
    output_multiplier: float
    final_logit_softcapping: float

    @classmethod
    def load(cls, directory: Path):
        raw = json.loads((directory / "config.json").read_text())
        if raw.get("model_type") != "muse_glimmer" or "quantization_config" in raw:
            raise ValueError("Expected Muse Glimmer BF16 safetensors")
        text = raw["text_config"]
        if (
            text["model_type"] != "muse_glimmer_text"
            or text["hidden_activation"] != "silu"
            or text["attention_bias"]
            or text["tie_word_embeddings"]
            or "quantization_config" in text
        ):
            raise ValueError("Unsupported Muse text configuration")
        rope = text["rope_parameters"]
        theta = float(rope["rope_theta"])
        layers = tuple(text["layer_types"])
        if (
            not layers
            or len(layers) != text["num_hidden_layers"]
            or set(layers) - {"sliding_attention", "full_attention"}
        ):
            raise ValueError("Invalid Muse layer types")
        expected = [theta if kind == "sliding_attention" else 0 for kind in layers]
        if rope["rope_type"] != "default" or text["layer_rope_theta"] != expected:
            raise ValueError("Expected local RoPE and global NoPE")
        return cls(
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            vocab_size=text["vocab_size"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            layer_types=layers,
            sliding_window=text["sliding_window"],
            max_position_embeddings=text["max_position_embeddings"],
            theta=theta,
            rms_norm_eps=text["rms_norm_eps"],
            post_norm_eps=text["post_norm_eps"],
            qk_scale_factor=text["qk_scale_factor"],
            output_multiplier=text["output_multiplier"],
            final_logit_softcapping=text["final_logit_softcapping"],
        )

    def validate(self, context: int, lengths: tuple[int, ...]):
        widths = (self.hidden_size, self.intermediate_size, self.head_dim, self.vocab_size)
        if any(x < 64 or x % 64 for x in widths):
            raise ValueError("Expected 64-aligned hidden, FFN, head and vocabulary dimensions")
        if (
            min(self.num_key_value_heads, self.num_attention_heads) <= 0
            or self.num_attention_heads % self.num_key_value_heads
        ):
            raise ValueError("Invalid grouped query attention head counts")
        if context < 64 or context % 64 or context > self.max_position_embeddings:
            raise ValueError("Invalid Muse context length")
        if self.sliding_window < 1 or any(s < 1 or self.sliding_window + s - 1 > context for s in lengths):
            raise ValueError("Sliding attention window plus bucket must fit in context")
        constants = (
            self.theta,
            self.rms_norm_eps,
            self.post_norm_eps,
            self.qk_scale_factor,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
        if any(x <= 0 or not math.isfinite(x) for x in constants):
            raise ValueError("Invalid Muse scaling or normalization constant")


class UnitNorm(nn.Module):
    def __init__(self, width, epsilon):
        self.norm = RMSNorm(width, epsilon)
        self.ones = DerivedConstant(f"muse.ones.{width}", (width,), "float16", Ones(width))

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x, self.ones.value())


class Projections(nn.Module):
    def __init__(self, cfg, bits):
        h = cfg.hidden_size
        channels = cfg.num_attention_heads * cfg.head_dim
        kv = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(h, channels, bits=bits, bias=False)
        self.k_proj = nn.Linear(h, kv, bits=bits, bias=False)
        self.v_proj = nn.Linear(h, kv, bits=bits, bias=False)
        self.gate_proj = nn.Linear(h, channels, bits=bits, bias=False)


class AttentionCore(nn.Module):
    def __init__(self, cfg: TextConfig, local: bool, seq: int, context: int, precision: QuantPrecision):
        self.cfg, self.local, self.seq = cfg, local, seq
        bits = precision.attention_weights
        h, d = cfg.hidden_size, cfg.head_dim
        self.channels = cfg.num_attention_heads * d
        self.o_proj = nn.Linear(self.channels, h, bits=bits, bias=False)
        self.qk_norm = UnitNorm(d, cfg.rms_norm_eps)
        self.cache = nn.KVCache(
            axis=2, need_align=True, write_back=True, max_attention_length=cfg.sliding_window if local else 0
        )
        if local:
            self.rope = nn.RoPE()
            for fn in ("cos", "sin"):
                table = DerivedConstant(
                    f"muse.rope.{cfg.theta}.{context}.{d}.{fn}",
                    (context, d),
                    "float16",
                    RopeTable(context, d, cfg.theta, fn),
                )
                setattr(self, fn, table)
            self.slice_cos = DynamicSlice(seq, 0)
            self.slice_sin = DynamicSlice(seq, 0)
            groups = cfg.num_attention_heads // cfg.num_key_value_heads
            self.qk = GroupMatMul(groups)
            self.masked = MaskedAdd()
            self.softmax = Softmax(dim=-1)
            self.pv = GroupMatMul(groups)
        else:
            bits = precision.attention_qkvp
            self.attn = FlashAttention(
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                scale=d**-0.5,
                q_bits=bits,
                k_bits=bits,
                v_bits=bits,
                p_bits=bits,
            )

    def attend(self, query, key, value, gate, past, current, mask, ports):
        cfg, s, d = self.cfg, self.seq, self.cfg.head_dim
        kv_shape = (1, s, cfg.num_key_value_heads, d)
        q = self.qk_norm(reshape(query, (1, s, cfg.num_attention_heads, d)))
        q = transpose(mul(q, cfg.qk_scale_factor), (0, 2, 1, 3))
        k = transpose(self.qk_norm(reshape(key, kv_shape)), (0, 2, 1, 3))
        v = transpose(reshape(value, kv_shape), (0, 2, 1, 3))
        if self.local:
            cos = reshape(self.slice_cos(self.cos.value(), past), (1, 1, s, d))
            sin = reshape(self.slice_sin(self.sin.value(), past), (1, 1, s, d))
            q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        k = self.cache(k, ports.key, valid_length=past, current_length=current)
        v = self.cache(v, ports.value, valid_length=past, current_length=current)
        if self.local:
            scores = self.qk(mul(q, d**-0.5), transpose(k, (0, 1, 3, 2)))
            result = self.pv(self.softmax(self.masked(scores, mask)), v)
        else:
            result = self.attn(q, k, v, past_seq_length=past, current_input_length=current)
        joined = reshape(transpose(result, (0, 2, 1, 3)), (1, s, self.channels))
        return self.o_proj(mul(joined, sigmoid(gate)))


class Attention(AttentionCore, Projections):
    def __init__(self, cfg, local, seq, context, precision):
        AttentionCore.__init__(self, cfg, local, seq, context, precision)
        Projections.__init__(self, cfg, precision.attention_weights)

    def forward(
        self, x: Tensor, past: Tensor, current: Tensor, mask: Tensor | None, ports: CachePorts[Tensor]
    ) -> Tensor:
        return self.attend(
            self.q_proj(x), self.k_proj(x), self.v_proj(x), self.gate_proj(x), past, current, mask, ports
        )


class FeedForward(nn.Module):
    def __init__(self, cfg, bits):
        h, f = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(h, f, bits=bits, bias=False)
        self.up_proj = nn.Linear(h, f, bits=bits, bias=False)
        self.down_proj = nn.Linear(f, h, bits=bits, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(x)), self.up_proj(x)))


class DecoderLayer(nn.Model):
    def __init__(self, cfg, index, seq, context, precision):
        self.first = index == 0
        if self.first:
            # Raw word embeddings and raw image projections are normalized exactly once.
            self.embed_norm = UnitNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.post_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.post_norm_eps)
        self.self_attn = Attention(cfg, cfg.layer_types[index] == "sliding_attention", seq, context, precision)
        self.mlp = FeedForward(cfg, precision.ffn_weights)
        self._configure_bindings()

    def _configure_bindings(self):
        # Only the four norms inside each decoder block store offsets from one.
        names = (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
        self.set_checkpoint_bindings(
            {f"{n}.weight": CheckpointBinding(f"{n}.weight", (TensorTransform.add(1),)) for n in names}
        )

    def compute(self, hidden, past, current, mask, ports):
        if self.first:
            hidden = self.embed_norm(hidden)
        x = self.self_attn(self.input_layernorm(hidden), past, current, mask, ports)
        hidden = add(hidden, self.post_attention_layernorm(x))
        return add(hidden, self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(hidden))))


class LocalLayer(DecoderLayer):
    def forward(self, hidden: Tensor, past: Tensor, current: Tensor, mask: Tensor, ports: CachePorts[Tensor]) -> Tensor:
        return self.compute(hidden, past, current, mask, ports)


class GlobalLayer(DecoderLayer):
    def forward(self, hidden: Tensor, past: Tensor, current: Tensor, ports: CachePorts[Tensor]) -> Tensor:
        return self.compute(hidden, past, current, None, ports)


class Head(nn.Model):
    def __init__(self, cfg, bits, *, argmax_only: bool = False):
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, bits=bits)
        self.cap = cfg.final_logit_softcapping
        self.factor = cfg.output_multiplier / self.cap
        self.argmax_only = bool(argmax_only)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.language_model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("lm_head.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        logits = self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))
        if self.argmax_only:
            # Softcap tanh(logits * factor) * cap is strictly monotonic for positive factor/cap.
            return argmax(logits, dim=-1, keepdim=False)
        return mul(tanh(mul(logits, self.factor)), self.cap)
