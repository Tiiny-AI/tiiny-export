"""Shared Qwen2 KV-cached Craft graph for VibeVoice 1.5B and Realtime 0.5B backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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
    relu,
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

from .config import VibeVoiceLanguageConfig


LANGUAGE_NORM_INPUT_DIVISOR = 16.0
HeadMode = Literal["none", "speech_tokens", "binary_eos"]


def _language_linear(in_features: int, out_features: int, *, bias: bool, bits: int) -> nn.Linear:
    # INT8 projections need wider activations to preserve the speech conditioning across layers.
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=16 if bits == 8 else 8))
    return nn.Linear(in_features, out_features, bias=bias, bits=bits, precision=precision)


def _causal_attention(cfg: VibeVoiceLanguageConfig, *, attention_bits: int, qkvp_bits: int) -> FlashAttention:
    # Preset voices supply precomputed K/V. Only widen the transient query and probabilities.
    query_bits = 16 if attention_bits == 8 else qkvp_bits
    return FlashAttention(
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        is_causal=True,
        q_bits=query_bits,
        k_bits=qkvp_bits,
        v_bits=qkvp_bits,
        p_bits=query_bits,
    )


@dataclass(frozen=True)
class VibeVoiceRopeTable:
    """FP32-computed half-rotate RoPE table quantized to FP16."""

    length: int
    head_dim: int
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        phase = np.outer(np.arange(self.length, dtype=np.float32), inv_freq)
        angles = np.concatenate((phase, phase), axis=-1)
        table = (np.sin(angles) if self.sine else np.cos(angles)).astype(np.float16)
        return np.ascontiguousarray(table.reshape(1, 1, self.length, self.head_dim))


class VibeVoiceQwen2Attention(nn.Module):
    """Qwen2 causal GQA attention with KVCache and dynamic RoPE slice."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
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
        self.q_proj = _language_linear(cfg.hidden_size, q_dim, bias=True, bits=attention_bits)
        self.k_proj = _language_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
        self.v_proj = _language_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
        self.o_proj = _language_linear(q_dim, cfg.hidden_size, bias=False, bits=attention_bits)

        self.join_rope = attention_bits == 8
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = _causal_attention(cfg, attention_bits=attention_bits, qkvp_bits=qkvp_bits)

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.sequence_length
        query = transpose(reshape(self.q_proj(hidden), (1, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        key = transpose(reshape(self.k_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        cos = DynamicSlice((seq,), (2,), (1,))(self.cos_table.value(), shared.valid)
        sin = DynamicSlice((seq,), (2,), (1,))(self.sin_table.value(), shared.valid)
        if self.join_rope:
            # A single rotary pass avoids unstable packed K writes at unaligned prefill offsets on XH2.
            qk = self.rope(concat((query, key), dim=1), cos, sin)
            query = Slice(1, 0, self.num_heads)(qk)
            key = Slice(1, self.num_heads, self.num_heads + self.num_kv_heads)(qk)
        else:
            query = self.rope(query, cos, sin)
            key = self.rope(key, cos, sin)

        keys = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        values = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(
            query, keys, values, past_seq_length=shared.valid, current_input_length=shared.current
        )
        flat = reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim))
        return self.o_proj(flat)


class VibeVoiceQwen2MLP(nn.Module):
    """Qwen2 SwiGLU feed-forward block."""

    def __init__(self, cfg: VibeVoiceLanguageConfig, *, ffn_bits: int) -> None:
        self.gate_proj = _language_linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=ffn_bits)
        self.up_proj = _language_linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=ffn_bits)
        self.down_proj = _language_linear(cfg.intermediate_size, cfg.hidden_size, bias=False, bits=ffn_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class VibeVoiceQwen2Layer(nn.Model):
    """Single VibeVoice Qwen2 decoder layer matching fixed-point RMSNorm scaling."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        norm_input_divisor: float,
        keep_last_token_before_mlp: bool,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.hidden_size = cfg.hidden_size
        self.input_scale = 1.0 / float(norm_input_divisor)
        self.keep_last_token_before_mlp = bool(keep_last_token_before_mlp) and sequence_length > 1

        scaled_eps = cfg.rms_norm_eps * (self.input_scale**2)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        self.self_attn = VibeVoiceQwen2Attention(
            cfg,
            sequence_length=sequence_length,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        self.mlp = VibeVoiceQwen2MLP(cfg, ffn_bits=ffn_bits)

    def _norm_scaled(self, norm: nn.RMSNorm, x: Tensor) -> Tensor:
        if self.input_scale == 1.0:
            return norm(x)
        return norm(mul(x, self.input_scale))

    @component
    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        attended = self.self_attn.forward(self._norm_scaled(self.input_layernorm, hidden), ports, shared)
        hidden = add(hidden, attended)
        if self.keep_last_token_before_mlp:
            hidden = reshape(gather(hidden, sub(shared.current, 1), dim=1), (1, 1, self.hidden_size))
        return add(hidden, self.mlp.forward(self._norm_scaled(self.post_attention_layernorm, hidden)))


class VibeVoiceLanguageNorm(nn.Model):
    """Final RMSNorm stage when no token/EOS projection head follows."""

    def __init__(self, cfg: VibeVoiceLanguageConfig, *, checkpoint_prefix: str) -> None:
        self.input_scale = 1.0 / LANGUAGE_NORM_INPUT_DIVISOR
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps * (self.input_scale**2))
        self.set_checkpoint_bindings(
            {"norm.weight": CheckpointBinding(f"{checkpoint_prefix}.norm.weight", absolute=True)}
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(mul(hidden, self.input_scale))


class VibeVoiceLanguageHead(nn.Model):
    """Final RMSNorm and aligned speech-token or binary-EOS projection."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        head_mode: HeadMode,
        head_bits: int,
        checkpoint_prefix: str,
        speech_token_ids: tuple[int, ...] = (),
        eos_checkpoint_prefix: str = "tts_eos_classifier",
    ) -> None:
        self.head_mode = head_mode
        self.input_scale = 1.0 / LANGUAGE_NORM_INPUT_DIVISOR
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps * (self.input_scale**2))
        bindings: dict[str, CheckpointBinding] = {
            "norm.weight": CheckpointBinding(f"{checkpoint_prefix}.norm.weight", absolute=True),
        }
        if head_mode == "speech_tokens":
            if not speech_token_ids:
                raise ValueError("speech_token_ids must be non-empty for head_mode='speech_tokens'")
            padded_width = ((len(speech_token_ids) + 63) // 64) * 64
            self.lm_head = _language_linear(cfg.hidden_size, padded_width, bias=False, bits=head_bits)
            transforms = [TensorTransform.take(axis=0, indices=tuple(int(i) for i in speech_token_ids))]
            if padded_width > len(speech_token_ids):
                transforms.append(TensorTransform.pad(axis=0, after=padded_width - len(speech_token_ids)))
            bindings["lm_head.weight"] = CheckpointBinding(
                f"{checkpoint_prefix}.embed_tokens.weight",
                tuple(transforms),
                absolute=True,
            )
        elif head_mode == "binary_eos":
            self.fc1 = _language_linear(cfg.hidden_size, cfg.hidden_size, bias=True, bits=head_bits)
            self.fc2 = _language_linear(cfg.hidden_size, 64, bias=True, bits=head_bits)
            bindings["fc1.weight"] = CheckpointBinding(f"{eos_checkpoint_prefix}.fc1.weight", absolute=True)
            bindings["fc1.bias"] = CheckpointBinding(f"{eos_checkpoint_prefix}.fc1.bias", absolute=True)
            bindings["fc2.weight"] = CheckpointBinding(
                f"{eos_checkpoint_prefix}.fc2.weight",
                (TensorTransform.pad(axis=0, after=63),),
                absolute=True,
            )
            bindings["fc2.bias"] = CheckpointBinding(
                f"{eos_checkpoint_prefix}.fc2.bias",
                (TensorTransform.pad(axis=0, after=63),),
                absolute=True,
            )
        else:
            raise ValueError(f"Unsupported projection head_mode: {head_mode!r}")
        self.set_checkpoint_bindings(bindings)

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm(mul(hidden, self.input_scale))
        if self.head_mode == "speech_tokens":
            return normed, self.lm_head(normed)
        return normed, self.fc2(relu(self.fc1(normed)))


class VibeVoiceLanguageModel(nn.Module):
    """Whole KV-cached VibeVoice Qwen2 model parameterizing layer count and output head."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        sequence_length: int,
        context_length: int,
        head_mode: HeadMode = "speech_tokens",
        has_final_norm: bool = True,
        keep_last_only: bool = True,
        checkpoint_prefix: str = "model.language_model",
        speech_token_ids: tuple[int, ...] = (),
        eos_checkpoint_prefix: str = "tts_eos_classifier",
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
        fp16_attn_layers: tuple[int, ...] = (),
    ) -> None:
        if not 64 <= context_length <= 65536 or context_length % 64:
            raise ValueError("VibeVoice context_length must be 64-aligned and <= 65536")
        if not 0 < sequence_length <= context_length:
            raise ValueError("sequence_length must satisfy 0 < sequence_length <= context_length")
        if head_mode != "none" and not has_final_norm:
            raise ValueError("VibeVoice language head requires has_final_norm=True")

        self.head_mode = head_mode
        self.has_final_norm = bool(has_final_norm)
        cos_table = DerivedConstant(
            f"vibevoice.llm.cos.c{context_length}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (1, 1, context_length, cfg.head_dim),
            "float16",
            VibeVoiceRopeTable(context_length, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"vibevoice.llm.sin.c{context_length}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (1, 1, context_length, cfg.head_dim),
            "float16",
            VibeVoiceRopeTable(context_length, cfg.head_dim, cfg.rope_theta, True),
        )
        layers_prefix = f"{checkpoint_prefix}.layers" if checkpoint_prefix else "layers"
        self.layers = nn.ModuleList(
            (
                VibeVoiceQwen2Layer(
                    cfg,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=16 if (idx in fp16_attn_layers) else qkvp_bits,
                    norm_input_divisor=1.0 if idx < 2 else LANGUAGE_NORM_INPUT_DIVISOR,
                    keep_last_token_before_mlp=keep_last_only and idx == cfg.num_hidden_layers - 1,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for idx in range(cfg.num_hidden_layers)
            ),
            checkpoint=layers_prefix,
        )
        if not self.has_final_norm:
            self.head = None
        elif head_mode == "none":
            self.head = VibeVoiceLanguageNorm(cfg, checkpoint_prefix=checkpoint_prefix)
        else:
            self.head = VibeVoiceLanguageHead(
                cfg,
                head_mode=head_mode,
                head_bits=head_bits,
                checkpoint_prefix=checkpoint_prefix,
                speech_token_ids=speech_token_ids,
                eos_checkpoint_prefix=eos_checkpoint_prefix,
            )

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
        if self.head is None:
            return {"hidden": hidden}
        if self.head_mode == "none":
            return {"hidden": self.head(hidden)}
        normed, projected = self.head(hidden)
        if self.head_mode == "speech_tokens":
            return {"hidden": normed, "logits": projected}
        return {"hidden": normed, "eos_logits": projected}


def define_vibevoice_language(
    cfg: VibeVoiceLanguageConfig,
    *,
    sequence_length: int,
    context_length: int,
    head_mode: HeadMode = "speech_tokens",
    has_final_norm: bool = True,
    keep_last_only: bool = True,
    checkpoint_prefix: str = "model.language_model",
    speech_token_ids: tuple[int, ...] = (),
    eos_checkpoint_prefix: str = "tts_eos_classifier",
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
    fp16_attn_layers: tuple[int, ...] = (),
) -> ProgramDefinition:
    """Trace a VibeVoice Qwen2 language model into a ``ProgramDefinition``."""
    model = VibeVoiceLanguageModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        head_mode=head_mode,
        has_final_norm=has_final_norm,
        keep_last_only=keep_last_only,
        checkpoint_prefix=checkpoint_prefix,
        speech_token_ids=speech_token_ids,
        eos_checkpoint_prefix=eos_checkpoint_prefix,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        fp16_attn_layers=fp16_attn_layers,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for idx in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    return define(model, tir.TensorSpec((1, sequence_length, cfg.hidden_size)), caches, shared)


def build_vibevoice_language_spec(
    cfg: VibeVoiceLanguageConfig,
    *,
    component_name: str,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    head_mode: HeadMode = "speech_tokens",
    has_final_norm: bool = True,
    keep_last_only: bool = True,
    checkpoint_prefix: str = "model.language_model",
    speech_token_ids: tuple[int, ...] = (),
    eos_checkpoint_prefix: str = "tts_eos_classifier",
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
    fp16_attn_layers: tuple[int, ...] = (),
) -> CraftGraphSpec:
    """Build a ``CraftGraphSpec`` for a VibeVoice language component bucket."""
    defn = define_vibevoice_language(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        head_mode=head_mode,
        has_final_norm=has_final_norm,
        keep_last_only=keep_last_only,
        checkpoint_prefix=checkpoint_prefix,
        speech_token_ids=speech_token_ids,
        eos_checkpoint_prefix=eos_checkpoint_prefix,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        cache_hmfp=cache_hmfp,
        fp16_attn_layers=fp16_attn_layers,
    )
    out_seq = 1 if keep_last_only else sequence_length
    outputs: dict[str, tir.TensorSpec] = {"hidden": tir.TensorSpec((1, out_seq, cfg.hidden_size))}
    if head_mode == "speech_tokens":
        padded = ((len(speech_token_ids) + 63) // 64) * 64
        outputs["logits"] = tir.TensorSpec((1, out_seq, padded))
    elif head_mode == "binary_eos":
        outputs["eos_logits"] = tir.TensorSpec((1, out_seq, 64))
    return CraftGraphSpec(
        component=component_name,
        bucket=sequence_length,
        name=graph_name,
        weight_group=component_name,
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
        ),
        inputs={
            "inputs_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs=outputs,
    )


class VibeVoiceDualCFGStage1(nn.Model):
    """Batched RMSNorm + Q/K/V projection + positive-branch RoPE/KVCache/FlashAttention."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        attention_bits: int,
        qkvp_bits: int,
        norm_input_divisor: float,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.input_scale = 1.0 / float(norm_input_divisor)
        scaled_eps = cfg.rms_norm_eps * (self.input_scale**2)

        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = _language_linear(cfg.hidden_size, q_dim, bias=True, bits=attention_bits)
        self.k_proj = _language_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
        self.v_proj = _language_linear(cfg.hidden_size, kv_dim, bias=True, bits=attention_bits)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = _causal_attention(cfg, attention_bits=attention_bits, qkvp_bits=qkvp_bits)

    @component
    def forward(
        self,
        hidden: Tensor,
        ports_pos: CachePorts[Tensor],
        shared_pos: SharedPorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        normed = (
            self.input_layernorm(hidden)
            if self.input_scale == 1.0
            else self.input_layernorm(mul(hidden, self.input_scale))
        )
        q_all = transpose(reshape(self.q_proj(normed), (1, 2, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k_all = transpose(reshape(self.k_proj(normed), (1, 2, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v_all = transpose(reshape(self.v_proj(normed), (1, 2, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        s0 = Slice(dim=2, start=0, stop=1)
        s1 = Slice(dim=2, start=1, stop=2)
        q_pos, q_neg = s0(q_all), s1(q_all)
        k_pos, k_neg = s0(k_all), s1(k_all)
        v_pos, v_neg = s0(v_all), s1(v_all)

        cos_pos = DynamicSlice((1,), (2,), (1,))(self.cos_table.value(), shared_pos.valid)
        sin_pos = DynamicSlice((1,), (2,), (1,))(self.sin_table.value(), shared_pos.valid)
        q_pos = self.rope(q_pos, cos_pos, sin_pos)
        k_pos = self.rope(k_pos, cos_pos, sin_pos)
        ks_pos = self.cache(k_pos, ports_pos.key, valid_length=shared_pos.valid, current_length=shared_pos.current)
        vs_pos = self.cache(v_pos, ports_pos.value, valid_length=shared_pos.valid, current_length=shared_pos.current)
        att_pos = self.attention(
            q_pos, ks_pos, vs_pos, past_seq_length=shared_pos.valid, current_input_length=shared_pos.current
        )
        return att_pos, q_neg, k_neg, v_neg


class VibeVoiceDualCFGStage2(nn.Model):
    """Negative-branch RoPE/KVCache/FlashAttention + batched O projection + RMSNorm + MLP."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        norm_input_divisor: float,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.input_scale = 1.0 / float(norm_input_divisor)
        scaled_eps = cfg.rms_norm_eps * (self.input_scale**2)

        q_dim = self.num_heads * self.head_dim
        self.o_proj = _language_linear(q_dim, cfg.hidden_size, bias=False, bits=attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        self.mlp = VibeVoiceQwen2MLP(cfg, ffn_bits=ffn_bits)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = _causal_attention(cfg, attention_bits=attention_bits, qkvp_bits=qkvp_bits)

    @component
    def forward(
        self,
        hidden: Tensor,
        att_pos: Tensor,
        q_neg: Tensor,
        k_neg: Tensor,
        v_neg: Tensor,
        ports_neg: CachePorts[Tensor],
        shared_neg: SharedPorts[Tensor],
    ) -> Tensor:
        cos_neg = DynamicSlice((1,), (2,), (1,))(self.cos_table.value(), shared_neg.valid)
        sin_neg = DynamicSlice((1,), (2,), (1,))(self.sin_table.value(), shared_neg.valid)
        q_neg = self.rope(q_neg, cos_neg, sin_neg)
        k_neg = self.rope(k_neg, cos_neg, sin_neg)
        ks_neg = self.cache(k_neg, ports_neg.key, valid_length=shared_neg.valid, current_length=shared_neg.current)
        vs_neg = self.cache(v_neg, ports_neg.value, valid_length=shared_neg.valid, current_length=shared_neg.current)
        att_neg = self.attention(
            q_neg, ks_neg, vs_neg, past_seq_length=shared_neg.valid, current_input_length=shared_neg.current
        )

        attended = concat((att_pos, att_neg), dim=2)
        flat = reshape(transpose(attended, (0, 2, 1, 3)), (1, 2, self.num_heads * self.head_dim))
        hidden = add(hidden, self.o_proj(flat))
        normed = (
            self.post_attention_layernorm(hidden)
            if self.input_scale == 1.0
            else self.post_attention_layernorm(mul(hidden, self.input_scale))
        )
        return add(hidden, self.mlp.forward(normed))


class VibeVoiceDualCFGLayer(nn.Module):
    """Two-stage decoder layer isolating pos/neg FlashAttention dynamic dispatch."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        layer_prefix: str,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        norm_input_divisor: float,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.stage1 = VibeVoiceDualCFGStage1(
            cfg,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            norm_input_divisor=norm_input_divisor,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.stage1.set_checkpoint_bindings(
            {
                "input_layernorm.weight": CheckpointBinding(f"{layer_prefix}.input_layernorm.weight", absolute=True),
                "q_proj.weight": CheckpointBinding(f"{layer_prefix}.self_attn.q_proj.weight", absolute=True),
                "q_proj.bias": CheckpointBinding(f"{layer_prefix}.self_attn.q_proj.bias", absolute=True),
                "k_proj.weight": CheckpointBinding(f"{layer_prefix}.self_attn.k_proj.weight", absolute=True),
                "k_proj.bias": CheckpointBinding(f"{layer_prefix}.self_attn.k_proj.bias", absolute=True),
                "v_proj.weight": CheckpointBinding(f"{layer_prefix}.self_attn.v_proj.weight", absolute=True),
                "v_proj.bias": CheckpointBinding(f"{layer_prefix}.self_attn.v_proj.bias", absolute=True),
            }
        )
        self.stage2 = VibeVoiceDualCFGStage2(
            cfg,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            qkvp_bits=qkvp_bits,
            norm_input_divisor=norm_input_divisor,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.stage2.set_checkpoint_bindings(
            {
                "o_proj.weight": CheckpointBinding(f"{layer_prefix}.self_attn.o_proj.weight", absolute=True),
                "post_attention_layernorm.weight": CheckpointBinding(
                    f"{layer_prefix}.post_attention_layernorm.weight", absolute=True
                ),
                "mlp.gate_proj.weight": CheckpointBinding(f"{layer_prefix}.mlp.gate_proj.weight", absolute=True),
                "mlp.up_proj.weight": CheckpointBinding(f"{layer_prefix}.mlp.up_proj.weight", absolute=True),
                "mlp.down_proj.weight": CheckpointBinding(f"{layer_prefix}.mlp.down_proj.weight", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        ports_pos: CachePorts[Tensor],
        ports_neg: CachePorts[Tensor],
        shared_pos: SharedPorts[Tensor],
        shared_neg: SharedPorts[Tensor],
    ) -> Tensor:
        att_pos, q_neg, k_neg, v_neg = self.stage1(hidden, ports_pos, shared_pos)
        return self.stage2(hidden, att_pos, q_neg, k_neg, v_neg, ports_neg, shared_neg)


class VibeVoiceDualCFGLanguageModel(nn.Module):
    """Batch=2 CFG single-step decode graph sharing weights across pos/neg branches."""

    def __init__(
        self,
        cfg: VibeVoiceLanguageConfig,
        *,
        context_length: int,
        head_mode: HeadMode = "speech_tokens",
        checkpoint_prefix: str = "model.language_model",
        speech_token_ids: tuple[int, ...] = (),
        eos_checkpoint_prefix: str = "tts_eos_classifier",
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
        fp16_attn_layers: tuple[int, ...] = (),
    ) -> None:
        self.head_mode = head_mode
        cos_table = DerivedConstant(
            f"vibevoice.llm.cos.c{context_length}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (1, 1, context_length, cfg.head_dim),
            "float16",
            VibeVoiceRopeTable(context_length, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"vibevoice.llm.sin.c{context_length}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (1, 1, context_length, cfg.head_dim),
            "float16",
            VibeVoiceRopeTable(context_length, cfg.head_dim, cfg.rope_theta, True),
        )
        layers_prefix = f"{checkpoint_prefix}.layers" if checkpoint_prefix else "layers"
        self.layers = nn.ModuleList(
            (
                VibeVoiceDualCFGLayer(
                    cfg,
                    layer_prefix=f"{layers_prefix}.{idx}",
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=16 if (idx in fp16_attn_layers) else qkvp_bits,
                    norm_input_divisor=1.0 if idx < 2 else LANGUAGE_NORM_INPUT_DIVISOR,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for idx in range(cfg.num_hidden_layers)
            )
        )
        self.head = VibeVoiceLanguageHead(
            cfg,
            head_mode=head_mode,
            head_bits=head_bits,
            checkpoint_prefix=checkpoint_prefix,
            speech_token_ids=speech_token_ids,
            eos_checkpoint_prefix=eos_checkpoint_prefix,
        )

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        caches_pos: tuple[CachePorts[Tensor], ...],
        caches_neg: tuple[CachePorts[Tensor], ...],
        shared_pos: SharedPorts[Tensor],
        shared_neg: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer, cp, cn in zip(self.layers, caches_pos, caches_neg, strict=True):
            hidden = layer.forward(hidden, cp, cn, shared_pos, shared_neg)
        normed, projected = self.head(hidden)
        if self.head_mode == "speech_tokens":
            return {"hidden": normed, "logits": projected}
        return {"hidden": normed, "eos_logits": projected}


def build_vibevoice_dual_cfg_language_spec(
    cfg: VibeVoiceLanguageConfig,
    *,
    component_name: str,
    graph_name: str,
    context_length: int,
    head_mode: HeadMode = "speech_tokens",
    checkpoint_prefix: str = "model.language_model",
    speech_token_ids: tuple[int, ...] = (),
    eos_checkpoint_prefix: str = "tts_eos_classifier",
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
    fp16_attn_layers: tuple[int, ...] = (),
) -> CraftGraphSpec:
    """Build a ``CraftGraphSpec`` for the VibeVoice batch=2 dual-CFG decode bucket."""
    model = VibeVoiceDualCFGLanguageModel(
        cfg,
        context_length=context_length,
        head_mode=head_mode,
        checkpoint_prefix=checkpoint_prefix,
        speech_token_ids=speech_token_ids,
        eos_checkpoint_prefix=eos_checkpoint_prefix,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        fp16_attn_layers=fp16_attn_layers,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches_pos = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    caches_neg = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    shared_pos = shared_length_ports()
    shared_neg = shared_length_ports()
    defn = define(model, tir.TensorSpec((1, 2, cfg.hidden_size)), caches_pos, caches_neg, shared_pos, shared_neg)
    outputs: dict[str, tir.TensorSpec] = {"hidden": tir.TensorSpec((1, 2, cfg.hidden_size))}
    if head_mode == "speech_tokens":
        padded = ((len(speech_token_ids) + 63) // 64) * 64
        outputs["logits"] = tir.TensorSpec((1, 2, padded))
    elif head_mode == "binary_eos":
        outputs["eos_logits"] = tir.TensorSpec((1, 2, 64))
    int32_1 = tir.TensorSpec((1,), "int32")
    return CraftGraphSpec(
        component=component_name,
        bucket="cfg2",
        name=graph_name,
        weight_group=component_name,
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
        ),
        inputs={
            "inputs_embeds": tir.TensorSpec((1, 2, cfg.hidden_size)),
            "valid_pos": int32_1,
            "current_pos": int32_1,
            "valid_neg": int32_1,
            "current_neg": int32_1,
        },
        outputs=outputs,
    )
