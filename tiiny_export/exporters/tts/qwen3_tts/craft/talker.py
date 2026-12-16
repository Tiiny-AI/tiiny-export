"""Craft talker LM definition and Qwen3 attention/MLP primitives for Qwen3-TTS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    define,
    gather,
    mul,
    nn,
    program,
    reshape,
    silu,
    sub,
    transpose,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy
from tiiny_export.exporters.common.craft import (
    CachePorts,
    CraftGraphSpec,
    SharedPorts,
    default_llm_build_options,
    kv_cache_ports,
    shared_length_ports,
)

from .config import Qwen3TTSTalkerCraftConfig


@dataclass(frozen=True)
class Qwen3RopeTable:
    """FP32-computed half-rotate 1D RoPE table quantized to FP16."""

    length: int
    head_dim: int
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        phase = np.outer(np.arange(self.length, dtype=np.float32), inv_freq)
        angles = np.concatenate((phase, phase), axis=-1)
        table = (np.sin(angles) if self.sine else np.cos(angles)).astype(np.float16)
        return np.ascontiguousarray(table)


class Qwen3TalkerAttention(nn.Module):
    """Qwen3 causal GQA attention with per-head Q/K RMSNorm and KV cache."""

    def __init__(
        self,
        cfg: Qwen3TTSTalkerCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        bias = cfg.attention_bias
        self.fused_qkv = attention_bits == 8
        if self.fused_qkv:
            self.qkv_proj = qwen3_linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=bias, bits=attention_bits)
            bindings = {}
            for field in ("weight", "bias") if bias else ("weight",):
                sources = tuple(f"{key}_proj.{field}" for key in ("q", "k", "v"))
                bindings[f"qkv_proj.{field}"] = CheckpointBinding(sources, (TensorTransform("concat", (0,)),))
            self.set_checkpoint_bindings(bindings)
        else:
            self.q_proj = qwen3_linear(cfg.hidden_size, q_dim, bias=bias, bits=attention_bits)
            self.k_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
            self.v_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
        self.o_proj = qwen3_linear(q_dim, cfg.hidden_size, bias=bias, bits=attention_bits)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        # Q and attention probabilities stay local. Keep the K/V cache at the configured width.
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
            q_bits=16 if attention_bits == 8 else qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=16 if attention_bits == 8 else qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.sequence_length
        if self.fused_qkv:
            packed = self.qkv_proj(hidden)
            q_dim = self.num_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            q = Slice(2, 0, q_dim)(packed)
            k = Slice(2, q_dim, q_dim + kv_dim)(packed)
            v = Slice(2, q_dim + kv_dim, q_dim + 2 * kv_dim)(packed)
        else:
            q, k, v = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
        q = transpose(self.q_norm(reshape(q, (1, seq, self.num_heads, self.head_dim))), (0, 2, 1, 3))
        k = transpose(self.k_norm(reshape(k, (1, seq, self.num_kv_heads, self.head_dim))), (0, 2, 1, 3))
        v = transpose(reshape(v, (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        # Both buckets share the projection. Joining the heads for RoPE only pays off in single-frame decode.
        if self.fused_qkv and seq == 1:
            rotated = self.rope(concat((q, k), dim=1), cos, sin)
            q = Slice(1, 0, self.num_heads)(rotated)
            k = Slice(1, self.num_heads, self.num_heads + self.num_kv_heads)(rotated)
        else:
            q = self.rope(q, cos, sin)
            k = self.rope(k, cos, sin)

        k = self.cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(q, k, v, past_seq_length=shared.valid, current_input_length=shared.current)
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))


def qwen3_linear(in_features: int, out_features: int, *, bias: bool, bits: int) -> nn.Linear:
    # With INT8 weights the extra activation bits reduce errors accumulated by successive codebooks.
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=16 if bits == 8 else 8))
    return nn.Linear(in_features, out_features, bias=bias, bits=bits, precision=precision)


class Qwen3SwiGLUMLP(nn.Module):
    """Standard Qwen3 SwiGLU FFN."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        ffn_bits: int,
        up_scale: float = 1.0,
    ) -> None:
        self.up_scale = up_scale
        self.gate_proj = qwen3_linear(hidden_size, intermediate_size, bias=False, bits=ffn_bits)
        self.up_proj = qwen3_linear(hidden_size, intermediate_size, bias=False, bits=ffn_bits)
        self.down_proj = qwen3_linear(intermediate_size, hidden_size, bias=False, bits=ffn_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        up = self.up_proj(hidden)
        if self.up_scale != 1.0:
            up = mul(up, self.up_scale)
        return self.down_proj(mul(silu(self.gate_proj(hidden)), up))


class Qwen3TalkerDecoderLayer(nn.Model):
    """One Qwen3 talker decoder layer with last-token gather before the final FFN."""

    def __init__(
        self,
        cfg: Qwen3TTSTalkerCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
        last_token: bool,
    ) -> None:
        self.last_token = last_token
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen3TalkerAttention(
            cfg,
            sequence_length=sequence_length,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, ffn_bits=ffn_bits)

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


class Qwen3TalkerHead(nn.Model):
    """Final RMSNorm and codec_head projection returning ``(hidden_states, logits)``."""

    def __init__(self, cfg: Qwen3TTSTalkerCraftConfig, *, head_bits: int) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.codec_head = qwen3_linear(cfg.hidden_size, cfg.vocab_size, bias=False, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("talker.model.norm.weight", absolute=True),
                "codec_head.weight": CheckpointBinding("talker.codec_head.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm(hidden)
        return normed, self.codec_head(normed)


class Qwen3TalkerModel(nn.Module):
    """Full KV-cached Qwen3-TTS talker LM."""

    def __init__(
        self,
        cfg: Qwen3TTSTalkerCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
    ) -> None:
        cos_table = DerivedConstant(
            f"qwen3_tts.talker.cos.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            Qwen3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"qwen3_tts.talker.sin.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            Qwen3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, True),
        )
        last_idx = cfg.num_hidden_layers - 1
        self.layers = nn.ModuleList(
            (
                Qwen3TalkerDecoderLayer(
                    cfg,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                    last_token=(idx == last_idx and sequence_length > 1),
                )
                for idx in range(cfg.num_hidden_layers)
            ),
            checkpoint="talker.model.layers",
        )
        self.head = Qwen3TalkerHead(cfg, head_bits=head_bits)

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        hidden_states, logits = self.head(hidden)
        return {"hidden_states": hidden_states, "logits": logits}


def define_qwen3_tts_talker(
    cfg: Qwen3TTSTalkerCraftConfig,
    *,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    """Trace Qwen3-TTS talker into a ``ProgramDefinition``."""
    model = Qwen3TalkerModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    return define(model, tir.TensorSpec((1, sequence_length, cfg.hidden_size)), caches, shared)


def build_qwen3_tts_talker_spec(
    cfg: Qwen3TTSTalkerCraftConfig,
    *,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    """Build ``CraftGraphSpec`` for one Qwen3-TTS talker sequence bucket."""
    defn = define_qwen3_tts_talker(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        cache_hmfp=cache_hmfp,
    )
    return CraftGraphSpec(
        component="talker",
        bucket=sequence_length,
        name=graph_name,
        weight_group="talker",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(num_layers=cfg.num_hidden_layers, cache_hmfp=cache_hmfp),
        inputs={
            "inputs_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs={
            "hidden_states": tir.TensorSpec((1, 1, cfg.hidden_size)),
            "logits": tir.TensorSpec((1, 1, cfg.vocab_size)),
        },
    )
