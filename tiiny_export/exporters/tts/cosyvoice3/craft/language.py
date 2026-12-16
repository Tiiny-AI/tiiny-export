"""Native Craft graph builder for CosyVoice3 RL Qwen2 speech language model."""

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

from .config import CosyVoice3LanguageCraftConfig


@dataclass(frozen=True)
class CosyVoice3RopeTable:
    """Neox-style Qwen2 RoPE cosine/sine table builder."""

    length: int
    head_dim: int
    rope_theta: float
    is_sin: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        positions = np.arange(self.length, dtype=np.float32)
        freqs = np.outer(positions, inv_freq)
        angles = np.concatenate((freqs, freqs), axis=-1)
        table = np.sin(angles) if self.is_sin else np.cos(angles)
        return np.ascontiguousarray(table.astype(np.float32))


def _speech_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool,
    bits: int,
    act_bits: int | None = None,
) -> nn.Linear:
    # The extra activation bits reduce speech-token KL against BF16. Weight bits always follow the request.
    resolved_act = act_bits if act_bits is not None else (16 if bits == 8 else 8)
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=resolved_act))
    return nn.Linear(in_features, out_features, bias=bias, bits=bits, precision=precision)


class CosyVoice3Qwen2Attention(nn.Module):
    """Qwen2 GQA attention with bias on Q/K/V, RoPE, KVCache, and FlashAttention."""

    def __init__(
        self,
        cfg: CosyVoice3LanguageCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.fused_qkv = attention_bits == 8
        if self.fused_qkv:
            self.qkv_proj = _speech_linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=True, bits=attention_bits)
            bindings = {}
            for field in ("weight", "bias"):
                sources = tuple(f"{name}_proj.{field}" for name in ("q", "k", "v"))
                bindings[f"qkv_proj.{field}"] = CheckpointBinding(sources, (TensorTransform("concat", (0,)),))
            self.set_checkpoint_bindings(bindings)
        else:
            self.q_proj = _speech_linear(cfg.hidden_size, q_dim, bias=True, bits=attention_bits)
            self.k_proj = _speech_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
            self.v_proj = _speech_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
        self.o_proj = _speech_linear(q_dim, cfg.hidden_size, bias=False, bits=attention_bits)

        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        # Keep K/V in the original cache format across prefill and decode.
        query_bits = 16 if attention_bits == 8 else qkvp_bits
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
            q_bits=query_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=query_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.sequence_length
        if self.fused_qkv:
            qk_heads = self.num_heads + self.num_kv_heads
            total_heads = qk_heads + self.num_kv_heads
            packed = reshape(self.qkv_proj(hidden), (1, seq, total_heads, self.head_dim))
        else:
            q = transpose(reshape(self.q_proj(hidden), (1, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
            k = transpose(reshape(self.k_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
            v = transpose(reshape(self.v_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        if self.fused_qkv:
            # Q and K use the same positions. Keep their head ranges together through RoPE.
            qk = self.rope(transpose(Slice(2, 0, qk_heads)(packed), (0, 2, 1, 3)), cos, sin)
            q = Slice(1, 0, self.num_heads)(qk)
            k = Slice(1, self.num_heads, qk_heads)(qk)
            v = transpose(Slice(2, qk_heads, total_heads)(packed), (0, 2, 1, 3))
        else:
            q = self.rope(q, cos, sin)
            k = self.rope(k, cos, sin)

        k = self.cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(q, k, v, past_seq_length=shared.valid, current_input_length=shared.current)
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))


class CosyVoice3SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, ffn_bits: int) -> None:
        self.gate_proj = _speech_linear(hidden_size, intermediate_size, bias=False, bits=ffn_bits)
        self.up_proj = _speech_linear(hidden_size, intermediate_size, bias=False, bits=ffn_bits)
        self.down_proj = _speech_linear(intermediate_size, hidden_size, bias=False, bits=ffn_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class CosyVoice3LanguageLayer(nn.Module):
    def __init__(
        self,
        cfg: CosyVoice3LanguageCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
        last_token: bool = False,
    ) -> None:
        self.last_token = bool(last_token)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = CosyVoice3Qwen2Attention(
            cfg,
            sequence_length=sequence_length,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = CosyVoice3SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, ffn_bits=ffn_bits)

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


class CosyVoice3LanguageHead(nn.Model):
    """Final RMSNorm and 64-aligned speech ``lm_head`` returning ``(hidden, logits)``."""

    def __init__(self, cfg: CosyVoice3LanguageCraftConfig, *, head_bits: int, act_bits: int | None = None) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = _speech_linear(
            cfg.hidden_size, cfg.padded_vocab_size, bias=False, bits=head_bits, act_bits=act_bits
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("llm.model.model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("craft.cosyvoice3.padded_lm_head.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm(hidden)
        return normed, self.lm_head(normed)


class CosyVoice3LanguageModel(nn.Module):
    """Full KV-cached CosyVoice3 RL Qwen2 speech LM."""

    def __init__(
        self,
        cfg: CosyVoice3LanguageCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
        act_bits: int | None = None,
    ) -> None:
        cos_table = DerivedConstant(
            f"cosyvoice3.lang.cos.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            CosyVoice3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"cosyvoice3.lang.sin.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            CosyVoice3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, True),
        )
        last_idx = cfg.num_hidden_layers - 1
        self.layers = nn.ModuleList(
            [
                CosyVoice3LanguageLayer(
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
            ],
            checkpoint="llm.model.model.layers",
        )
        self.head = CosyVoice3LanguageHead(cfg, head_bits=head_bits, act_bits=act_bits)

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for idx, layer in enumerate(self.layers):
            hidden = layer(hidden, caches[idx], shared)
        hidden, logits = self.head(hidden)
        return {"hidden": hidden, "logits": logits}


def define_cosyvoice3_language(
    cfg: CosyVoice3LanguageCraftConfig,
    *,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    act_bits: int | None = None,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    model = CosyVoice3LanguageModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        act_bits=act_bits,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    return define(
        model,
        tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
        caches,
        shared_length_ports(),
    )


def build_cosyvoice3_language_spec(
    cfg: CosyVoice3LanguageCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    act_bits: int | None = None,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    defn = define_cosyvoice3_language(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        act_bits=act_bits,
        cache_hmfp=cache_hmfp,
    )
    return CraftGraphSpec(
        component="language",
        bucket=bucket,
        name=graph_name,
        weight_group="language",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
            flash_attention=2,
        ),
        inputs={
            "inputs_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs={
            "hidden": tir.TensorSpec((1, 1, cfg.hidden_size)),
            "logits": tir.TensorSpec((1, 1, cfg.padded_vocab_size)),
        },
    )


__all__ = [
    "CosyVoice3LanguageModel",
    "CosyVoice3RopeTable",
    "build_cosyvoice3_language_spec",
    "define_cosyvoice3_language",
]
