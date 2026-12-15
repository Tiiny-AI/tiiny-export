"""Craft Qwen3 CFG denoiser graph for OmniVoice TTS."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    FlashAttention,
    QuantizationPolicy,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    argmax,
    cast,
    concat,
    exp,
    full,
    gather,
    group_matmul,
    log,
    masked_add,
    mul,
    nn,
    reduce_max,
    reduce_sum,
    repeat_interleave,
    reshape,
    silu,
    softmax,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import (
    StaticAttentionStage,
    pack_kv_if_hmfp8,
    qkv_workspace_specs,
)
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class OmniVoiceDenoiserConfig:
    """Architecture parameters for OmniVoice's bidirectional Qwen3 CFG denoiser."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool
    max_position_embeddings: int
    num_audio_codebook: int
    audio_vocab_size: int
    audio_mask_id: int

    @property
    def logit_vocab_size(self) -> int:
        return (self.audio_vocab_size + 63) // 64 * 64

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
            self.num_audio_codebook,
            self.audio_vocab_size,
        )
        if min(positive) <= 0:
            raise ValueError("OmniVoice denoiser dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("OmniVoice denoiser requires integral GQA ratio and even head_dim")
        if not 0 <= self.audio_mask_id < self.audio_vocab_size:
            raise ValueError("audio_mask_id must lie within [0, audio_vocab_size)")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OmniVoiceDenoiserConfig:
        if raw.get("model_type") != "omnivoice":
            raise ValueError(f"Expected model_type='omnivoice', got {raw.get('model_type')!r}")
        llm = raw.get("llm_config")
        if not isinstance(llm, dict) or llm.get("model_type") != "qwen3":
            raise ValueError("Expected an OmniVoice checkpoint with llm_config.model_type == 'qwen3'")
        if llm.get("hidden_act", "silu") != "silu":
            raise ValueError(f"Unsupported Qwen3 activation: {llm.get('hidden_act')!r}")
        rope_parameters = llm.get("rope_parameters") or {}
        if rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("OmniVoice Craft export currently supports default Qwen3 RoPE only")
        rope_theta = float(rope_parameters.get("rope_theta", llm.get("rope_theta", 1000000.0)))
        hidden_size = int(llm["hidden_size"])
        num_attention_heads = int(llm["num_attention_heads"])
        head_dim = int(llm.get("head_dim", hidden_size // num_attention_heads))
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(llm["intermediate_size"]),
            num_hidden_layers=int(llm["num_hidden_layers"]),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(llm["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(llm.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            attention_bias=bool(llm.get("attention_bias", False)),
            max_position_embeddings=int(llm.get("max_position_embeddings", 32768)),
            num_audio_codebook=int(raw["num_audio_codebook"]),
            audio_vocab_size=int(raw["audio_vocab_size"]),
            audio_mask_id=int(raw["audio_mask_id"]),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> OmniVoiceDenoiserConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def validate_sequence_length(self, sequence_length: int) -> None:
        if type(sequence_length) is not int or sequence_length <= 0 or sequence_length % 64:
            raise ValueError("sequence_length must be a positive multiple of 64")
        if sequence_length > self.max_position_embeddings:
            raise ValueError(
                f"sequence_length {sequence_length} exceeds max_position_embeddings {self.max_position_embeddings}"
            )


@dataclass(frozen=True)
class _OmniVoiceRopeTable:
    sequence_length: int
    head_dim: int
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        frequencies = np.outer(np.arange(self.sequence_length, dtype=np.float32), inv_freq)
        angles = np.concatenate((frequencies, frequencies), axis=-1)
        table = np.sin(angles) if self.sine else np.cos(angles)
        return np.ascontiguousarray(table.astype(np.float16).reshape(1, 1, self.sequence_length, self.head_dim))


@dataclass(frozen=True)
class _OmniVoiceVocabMask:
    audio_vocab_size: int
    logit_vocab_size: int
    audio_mask_id: int
    kind: Literal["valid_vocab", "padding_mask", "sample_vocab", "sample_mask"]

    def build(self) -> np.ndarray:
        valid = np.zeros((1, 1, 1, self.logit_vocab_size), dtype=np.float32)
        valid[..., : self.audio_vocab_size] = 1.0
        if self.kind == "valid_vocab":
            result = valid
        elif self.kind == "padding_mask":
            result = (1.0 - valid) * -65504.0
        else:
            sample = valid.copy()
            sample[..., self.audio_mask_id] = 0.0
            result = sample if self.kind == "sample_vocab" else (1.0 - sample) * -65504.0
        return np.ascontiguousarray(result.astype(np.float16))


NATIVE_ATTENTION_MAX_SEQUENCE_LENGTH: int = 256


class OmniVoiceDenoiserAttention(nn.Module):
    """Bidirectional Qwen3 self-attention across the two CFG rows."""

    def __init__(
        self,
        cfg: OmniVoiceDenoiserConfig,
        sequence_length: int,
        *,
        bits: int,
        use_flash_attention: bool = True,
    ) -> None:
        self.sequence_length = sequence_length
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.groups = self.heads // self.kv_heads
        self.scale = self.head_dim**-0.5
        self.use_flash_attention = bool(use_flash_attention)

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        # Share the activation conversion on short sequences. Retain the original FlashAttention schedule.
        self.fused_qkv = bits == 8 and not self.use_flash_attention
        if self.fused_qkv:
            self.qkv_proj = nn.Linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=cfg.attention_bias, bits=bits)
            bindings = {}
            for field in ("weight", "bias") if cfg.attention_bias else ("weight",):
                sources = tuple(f"{name}_proj.{field}" for name in ("q", "k", "v"))
                bindings[f"qkv_proj.{field}"] = CheckpointBinding(sources, (TensorTransform("concat", (0,)),))
            self.set_checkpoint_bindings(bindings)
        else:
            self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=cfg.attention_bias, bits=bits)
            self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, bits=bits)
            self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, bits=bits)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=cfg.attention_bias, bits=bits)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        self.rope_cos = DerivedConstant(
            f"omnivoice.denoiser.rope.cos.s{sequence_length}.d{self.head_dim}.t{cfg.rope_theta}",
            (1, 1, sequence_length, self.head_dim),
            "float16",
            _OmniVoiceRopeTable(sequence_length, self.head_dim, cfg.rope_theta, False),
        )
        self.rope_sin = DerivedConstant(
            f"omnivoice.denoiser.rope.sin.s{sequence_length}.d{self.head_dim}.t{cfg.rope_theta}",
            (1, 1, sequence_length, self.head_dim),
            "float16",
            _OmniVoiceRopeTable(sequence_length, self.head_dim, cfg.rope_theta, True),
        )
        if self.use_flash_attention:
            self.attn = FlashAttention(
                num_heads=self.heads,
                num_kv_heads=self.kv_heads,
                is_causal=False,
            )

    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        seq = self.sequence_length
        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        packed = self.qkv_proj(hidden) if self.fused_qkv else None
        q = Slice(2, 0, q_dim)(packed) if packed is not None else self.q_proj(hidden)
        query = transpose(self.q_norm(reshape(q, (2, seq, self.heads, self.head_dim))), (0, 2, 1, 3))
        k = Slice(2, q_dim, q_dim + kv_dim)(packed) if packed is not None else self.k_proj(hidden)
        key = transpose(self.k_norm(reshape(k, (2, seq, self.kv_heads, self.head_dim))), (0, 2, 1, 3))
        v = Slice(2, q_dim + kv_dim, q_dim + 2 * kv_dim)(packed) if packed is not None else self.v_proj(hidden)
        value = transpose(reshape(v, (2, seq, self.kv_heads, self.head_dim)), (0, 2, 1, 3))

        cosine = self.rope_cos.value()
        sine = self.rope_sin.value()
        query = RoPE()(query, cosine, sine)
        key = RoPE()(key, cosine, sine)

        if self.use_flash_attention:
            attended = self.attn(query, key, value, mask=attention_mask)
        else:
            q_3d = reshape(mul(query, self.scale), (2 * self.heads, seq, self.head_dim))
            k_t_3d = reshape(transpose(key, (0, 1, 3, 2)), (2 * self.kv_heads, self.head_dim, seq))
            scores = reshape(group_matmul(q_3d, k_t_3d, self.groups), (2, self.heads, seq, seq))
            probs = softmax(masked_add(scores, attention_mask), dim=-1)
            probs_3d = reshape(probs, (2 * self.heads, seq, seq))
            v_3d = reshape(value, (2 * self.kv_heads, seq, self.head_dim))
            attended = reshape(group_matmul(probs_3d, v_3d, self.groups), (2, self.heads, seq, self.head_dim))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (2, seq, self.heads * self.head_dim)))


class OmniVoiceDenoiserMLP(nn.Module):
    """SwiGLU FFN block for OmniVoice denoiser."""

    def __init__(self, cfg: OmniVoiceDenoiserConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=bits)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=bits)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class OmniVoiceDenoiserLayer(nn.Model):
    """One Qwen3 transformer layer shared across CFG branches."""

    def __init__(
        self,
        cfg: OmniVoiceDenoiserConfig,
        sequence_length: int,
        *,
        attention_bits: int,
        ffn_bits: int,
        use_flash_attention: bool = True,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = OmniVoiceDenoiserAttention(
            cfg,
            sequence_length,
            bits=attention_bits,
            use_flash_attention=use_flash_attention,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = OmniVoiceDenoiserMLP(cfg, bits=ffn_bits)

    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), attention_mask))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class OmniVoiceDenoiserHead(nn.Model):
    """Final RMSNorm, target gather, padded audio head projection, CFG merge, and candidate scoring."""

    def __init__(self, cfg: OmniVoiceDenoiserConfig, sequence_length: int, *, head_bits: int) -> None:
        self.sequence_length = sequence_length
        self.hidden_size = cfg.hidden_size
        self.num_codebooks = cfg.num_audio_codebook
        self.logit_vocab_size = cfg.logit_vocab_size

        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.audio_heads = nn.Linear(
            cfg.hidden_size,
            cfg.num_audio_codebook * cfg.logit_vocab_size,
            bias=False,
            bits=head_bits,
            # CFG amplifies rounding in the audio logits. Protect just this projection for INT8.
            precision=QuantizationPolicy(activations=ActivationQuantization(bits=16 if head_bits == 8 else 8)),
        )
        vocab_pad = cfg.logit_vocab_size - cfg.audio_vocab_size
        if vocab_pad == 0:
            head_binding = CheckpointBinding("audio_heads.weight", absolute=True)
        else:
            head_binding = CheckpointBinding(
                "audio_heads.weight",
                (
                    TensorTransform("reshape", (cfg.num_audio_codebook, cfg.audio_vocab_size, cfg.hidden_size)),
                    TensorTransform.pad(axis=1, before=0, after=vocab_pad),
                    TensorTransform("reshape", (cfg.num_audio_codebook * cfg.logit_vocab_size, cfg.hidden_size)),
                ),
                absolute=True,
            )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("llm.norm.weight", absolute=True),
                "audio_heads.weight": head_binding,
            }
        )

        vocab_tag = f"v{cfg.audio_vocab_size}.p{cfg.logit_vocab_size}.m{cfg.audio_mask_id}"
        mask_shape = (1, 1, 1, cfg.logit_vocab_size)
        self.valid_vocab = DerivedConstant(
            f"omnivoice.denoiser.valid_vocab.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "valid_vocab"),
        )
        self.padding_mask = DerivedConstant(
            f"omnivoice.denoiser.padding_mask.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "padding_mask"),
        )
        self.sample_vocab = DerivedConstant(
            f"omnivoice.denoiser.sample_vocab.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "sample_vocab"),
        )
        self.sample_mask = DerivedConstant(
            f"omnivoice.denoiser.sample_mask.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "sample_mask"),
        )

    def forward(
        self,
        hidden: Tensor,
        target_indices: Tensor,
        guidance_scale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        seq = self.sequence_length
        normed = reshape(self.norm(hidden), (2 * seq, self.hidden_size))
        selected = gather(normed, reshape(target_indices, (2 * seq,)), dim=0)
        logits = reshape(
            self.audio_heads(selected),
            (2, seq, self.num_codebooks, self.logit_vocab_size),
        )
        conditional = Slice(0, 0, 1)(logits)
        unconditional = Slice(0, 1, 2)(logits)
        guided = add(conditional, mul(guidance_scale, sub(conditional, unconditional)))

        padding_mask = self.padding_mask.value()
        valid_vocab = self.valid_vocab.value()
        sample_vocab = self.sample_vocab.value()
        sample_mask = self.sample_mask.value()

        maximum = reduce_max(add(guided, padding_mask), dim=-1, keepdim=True)
        shifted = add(mul(sub(guided, maximum), valid_vocab), padding_mask)
        candidates = add(mul(shifted, sample_vocab), sample_mask)
        prediction = argmax(candidates, dim=-1)
        confidence = sub(reduce_max(candidates, dim=-1), log(reduce_sum(exp(shifted), dim=-1)))
        return prediction, confidence, guided


def build_omnivoice_denoiser(
    cfg: OmniVoiceDenoiserConfig,
    *,
    sequence_length: int = 64,
    attention_bits: int = 4,
    ffn_bits: int = 4,
    head_bits: int = 4,
    use_flash_attention: bool | None = None,
) -> ComponentGraph:
    """Build one Craft graph for a fixed sequence-length OmniVoice CFG denoiser step."""
    cfg.validate_sequence_length(sequence_length)
    for bits_name, value in (("attention_bits", attention_bits), ("ffn_bits", ffn_bits), ("head_bits", head_bits)):
        if value not in (4, 8):
            raise ValueError(f"{bits_name} must be 4 or 8")

    resolved_flash = (
        sequence_length > NATIVE_ATTENTION_MAX_SEQUENCE_LENGTH
        if use_flash_attention is None
        else bool(use_flash_attention)
    )
    builder = GraphBuilder(head_bits)
    layer_stage = builder.stage(
        OmniVoiceDenoiserLayer(
            cfg,
            sequence_length,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            use_flash_attention=resolved_flash,
        ),
        prefix="llm.layers",
        indices=range(cfg.num_hidden_layers),
    )
    head_stage = builder.stage(OmniVoiceDenoiserHead(cfg, sequence_length, head_bits=head_bits), prefix="")

    inputs = {
        "input_embeds": tir.TensorSpec((2, sequence_length, cfg.hidden_size)),
        "attention_mask": tir.TensorSpec((2, 1, 1, sequence_length)),
        "target_indices": tir.TensorSpec((2, sequence_length), "int32"),
        "guidance_scale": tir.TensorSpec((1, 1, 1, cfg.logit_vocab_size)),
    }
    outputs = {
        "token_ids": tir.TensorSpec((1, sequence_length, cfg.num_audio_codebook), "int32"),
        "confidence": tir.TensorSpec((1, sequence_length, cfg.num_audio_codebook)),
        "audio_logits": tir.TensorSpec((1, sequence_length, cfg.num_audio_codebook, cfg.logit_vocab_size)),
    }

    graph = tir.GraphBuilder(inputs)
    hidden, attention_mask, target_indices, guidance_scale = graph.inputs
    with graph.loop(cfg.num_hidden_layers):
        hidden = graph.call(layer_stage, hidden, attention_mask, outputs=(hidden,))
    token_ids, confidence, audio_logits = graph.call(head_stage, hidden, target_indices, guidance_scale, outputs=3)
    program = graph.build({"token_ids": token_ids, "confidence": confidence, "audio_logits": audio_logits})
    return builder.finish(f"denoiser_s{sequence_length}", "denoiser", program, inputs, outputs)


class PackCFGRowsWindow(nn.Model):
    """Repack a ``[2, window, H]`` CFG input window into axis-1 contiguous ``[1, window, 2, H]``."""

    def __init__(self, window: int, hidden_size: int) -> None:
        self.window = window
        self.hidden_size = hidden_size

    def forward(self, embeds: Tensor) -> Tensor:
        return reshape(transpose(embeds, (1, 0, 2)), (1, self.window, 2, self.hidden_size))


class SplitMaskRows(nn.Model):
    """Split a ``[2, 1, 1, capacity]`` CFG attention mask into two ``[1, 1, 1, capacity]`` buffers."""

    def forward(self, mask: Tensor) -> tuple[Tensor, Tensor]:
        return Slice(0, 0, 1)(mask), Slice(0, 1, 2)(mask)


class OmniVoiceRopeStage(nn.Model):
    """Emit static ``[1, 1, capacity, head_dim]`` RoPE cos/sin workspaces once before layer loops."""

    def __init__(self, cfg: OmniVoiceDenoiserConfig, capacity: int) -> None:
        self.rope_cos = DerivedConstant(
            f"omnivoice.denoiser.rope.cos.s{capacity}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (1, 1, capacity, cfg.head_dim),
            "float16",
            _OmniVoiceRopeTable(capacity, cfg.head_dim, cfg.rope_theta, False),
        )
        self.rope_sin = DerivedConstant(
            f"omnivoice.denoiser.rope.sin.s{capacity}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (1, 1, capacity, cfg.head_dim),
            "float16",
            _OmniVoiceRopeTable(capacity, cfg.head_dim, cfg.rope_theta, True),
        )

    def forward(self, trigger: Tensor) -> tuple[Tensor, Tensor]:
        del trigger
        return add(self.rope_cos.value(), 0.0), add(self.rope_sin.value(), 0.0)


class OmniVoiceWindowQKV(nn.Model):
    """CFG-batched windowed norm, QKV projection, Q/K norm, RoPE, GQA expansion, and branch KV pack."""

    def __init__(
        self,
        cfg: OmniVoiceDenoiserConfig,
        window: int,
        *,
        bits: int,
        kv_precision: str = "hmfp8",
    ) -> None:
        self.window = window
        self.hidden_size = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim**-0.5
        self.kv_precision = kv_precision

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=cfg.attention_bias, bits=bits)
        self.self_attn.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, bits=bits)
        self.self_attn.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, bits=bits)
        self.self_attn.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.self_attn.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = RoPE()

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        win = self.window
        normed = self.input_layernorm(reshape(hidden, (1, 2 * win, self.hidden_size)))

        attn = self.self_attn
        q_all = attn.q_norm(reshape(attn.q_proj(normed), (win, 2, self.heads, self.head_dim)))
        k_all = attn.k_norm(reshape(attn.k_proj(normed), (win, 2, self.kv_heads, self.head_dim)))
        v_all = reshape(attn.v_proj(normed), (win, 2, self.kv_heads, self.head_dim))

        q_b = mul(self.rope(transpose(q_all, (1, 2, 0, 3)), cos, sin), self.scale)
        k_b = self.rope(transpose(k_all, (1, 2, 0, 3)), cos, sin)
        v_b = transpose(v_all, (1, 2, 0, 3))
        if self.kv_heads != self.heads:
            repeats = self.heads // self.kv_heads
            k_b = repeat_interleave(k_b, repeats, dim=1)
            v_b = repeat_interleave(v_b, repeats, dim=1)

        q0, q1 = Slice(0, 0, 1)(q_b), Slice(0, 1, 2)(q_b)
        k0, v0 = pack_kv_if_hmfp8(
            Slice(0, 0, 1)(k_b),
            Slice(0, 0, 1)(v_b),
            kv_precision=self.kv_precision,
        )
        k1, v1 = pack_kv_if_hmfp8(
            Slice(0, 1, 2)(k_b),
            Slice(0, 1, 2)(v_b),
            kv_precision=self.kv_precision,
        )
        return q0, k0, v0, q1, k1, v1


class OmniVoiceWindowPost(nn.Model):
    """CFG-batched windowed output projection, residual add, post-attention RMSNorm, and SwiGLU MLP."""

    def __init__(
        self,
        cfg: OmniVoiceDenoiserConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.hidden_size = cfg.hidden_size
        self.q_dim = cfg.num_attention_heads * cfg.head_dim
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(
            self.q_dim,
            cfg.hidden_size,
            bias=cfg.attention_bias,
            bits=attention_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = OmniVoiceDenoiserMLP(cfg, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        ctx_0: Tensor,
        ctx_1: Tensor,
    ) -> Tensor:
        win = self.window
        c0 = reshape(transpose(ctx_0, (0, 2, 1, 3)), (1, win, 1, self.q_dim))
        c1 = reshape(transpose(ctx_1, (0, 2, 1, 3)), (1, win, 1, self.q_dim))
        merged = reshape(concat((c0, c1), dim=2), (1, 2 * win, self.q_dim))

        h_flat = reshape(hidden, (1, 2 * win, self.hidden_size))
        attended = add(h_flat, self.self_attn.o_proj(merged))
        result = add(attended, self.mlp(self.post_attention_layernorm(attended)))
        return reshape(result, (1, win, 2, self.hidden_size))


class OmniVoiceWindowNorm(nn.Model):
    """CFG-batched windowed final RMSNorm splitting back into ``[1, window, H]`` branch outputs."""

    def __init__(self, cfg: OmniVoiceDenoiserConfig, window: int) -> None:
        self.window = window
        self.hidden_size = cfg.hidden_size
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("llm.norm.weight", absolute=True)})

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = reshape(
            self.norm(reshape(hidden, (1, 2 * self.window, self.hidden_size))),
            (1, self.window, 2, self.hidden_size),
        )
        row_0 = reshape(Slice(2, 0, 1)(normed), (1, self.window, self.hidden_size))
        row_1 = reshape(Slice(2, 1, 2)(normed), (1, self.window, self.hidden_size))
        return row_0, row_1


class OmniVoiceGatherTargets(nn.Model):
    """Gather normalized CFG branch buffers by ``target_indices`` into an FP16 workspace."""

    def __init__(self, cfg: OmniVoiceDenoiserConfig, capacity: int) -> None:
        self.capacity = capacity
        self.hidden_size = cfg.hidden_size

    def forward(self, normed_0: Tensor, normed_1: Tensor, target_indices: Tensor) -> Tensor:
        normed = reshape(concat((normed_0, normed_1), dim=1), (2 * self.capacity, self.hidden_size))
        selected = gather(normed, reshape(target_indices, (2 * self.capacity,)), dim=0)
        return reshape(selected, (2, self.capacity, self.hidden_size))


class OmniVoiceWindowHead(nn.Model):
    """Windowed audio head projection, CFG guidance merge, confidence, and FP16-packed argmax."""

    def __init__(
        self,
        cfg: OmniVoiceDenoiserConfig,
        head_window: int,
        *,
        head_bits: int,
        meta_width: int,
    ) -> None:
        self.head_window = head_window
        self.hidden_size = cfg.hidden_size
        self.num_codebooks = cfg.num_audio_codebook
        self.logit_vocab_size = cfg.logit_vocab_size
        self.meta_width = meta_width

        self.audio_heads = nn.Linear(
            cfg.hidden_size,
            cfg.num_audio_codebook * cfg.logit_vocab_size,
            bias=False,
            bits=head_bits,
        )
        vocab_pad = cfg.logit_vocab_size - cfg.audio_vocab_size
        if vocab_pad == 0:
            head_binding = CheckpointBinding("audio_heads.weight", absolute=True)
        else:
            head_binding = CheckpointBinding(
                "audio_heads.weight",
                (
                    TensorTransform("reshape", (cfg.num_audio_codebook, cfg.audio_vocab_size, cfg.hidden_size)),
                    TensorTransform.pad(axis=1, before=0, after=vocab_pad),
                    TensorTransform("reshape", (cfg.num_audio_codebook * cfg.logit_vocab_size, cfg.hidden_size)),
                ),
                absolute=True,
            )
        self.set_checkpoint_bindings({"audio_heads.weight": head_binding})

        vocab_tag = f"v{cfg.audio_vocab_size}.p{cfg.logit_vocab_size}.m{cfg.audio_mask_id}"
        mask_shape = (1, 1, 1, cfg.logit_vocab_size)
        self.valid_vocab = DerivedConstant(
            f"omnivoice.denoiser.valid_vocab.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "valid_vocab"),
        )
        self.padding_mask = DerivedConstant(
            f"omnivoice.denoiser.padding_mask.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "padding_mask"),
        )
        self.sample_vocab = DerivedConstant(
            f"omnivoice.denoiser.sample_vocab.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "sample_vocab"),
        )
        self.sample_mask = DerivedConstant(
            f"omnivoice.denoiser.sample_mask.{vocab_tag}",
            mask_shape,
            "float16",
            _OmniVoiceVocabMask(cfg.audio_vocab_size, cfg.logit_vocab_size, cfg.audio_mask_id, "sample_mask"),
        )

    def forward(
        self,
        selected_window: Tensor,
        guidance_scale: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hw = self.head_window
        logits = reshape(
            self.audio_heads(reshape(selected_window, (2 * hw, self.hidden_size))),
            (2, hw, self.num_codebooks, self.logit_vocab_size),
        )
        conditional = Slice(0, 0, 1)(logits)
        unconditional = Slice(0, 1, 2)(logits)
        guided = add(conditional, mul(guidance_scale, sub(conditional, unconditional)))

        valid_vocab = self.valid_vocab.value()
        padding_mask = self.padding_mask.value()
        sample_vocab = self.sample_vocab.value()
        sample_mask = self.sample_mask.value()

        maximum = reduce_max(add(guided, padding_mask), dim=-1, keepdim=True)
        shifted = add(mul(sub(guided, maximum), valid_vocab), padding_mask)
        candidates = add(mul(shifted, sample_vocab), sample_mask)
        confidence = sub(reduce_max(candidates, dim=-1), log(reduce_sum(exp(shifted), dim=-1)))
        token_ids_fp16 = cast(argmax(candidates, dim=-1), "float16")
        pad_width = self.meta_width - 2 * self.num_codebooks
        parts = [confidence, token_ids_fp16]
        if pad_width > 0:
            parts.append(full((1, hw, pad_width), 0.0, dtype="float16"))
        packed_meta = concat(tuple(parts), dim=-1)
        return packed_meta, guided


class OmniVoiceHeadUnpack(nn.Model):
    """Unpack ``int32`` token IDs and ``float16`` confidence scores from aligned metadata buffer."""

    def __init__(self, num_codebooks: int) -> None:
        self.num_codebooks = num_codebooks

    def forward(self, packed_meta: Tensor) -> tuple[Tensor, Tensor]:
        confidence = Slice(2, 0, self.num_codebooks)(packed_meta)
        token_ids = cast(Slice(2, self.num_codebooks, 2 * self.num_codebooks)(packed_meta), "int32")
        return token_ids, confidence


def build_omnivoice_denoiser_dynamic(
    cfg: OmniVoiceDenoiserConfig,
    *,
    capacity: int = 1024,
    qkv_window: int | None = None,
    post_window: int | None = None,
    head_window: int | None = None,
    attention_tiles: tuple[int, int] | None = None,
    head_tile: int | None = None,
    kv_precision: Literal["hmfp8", "float16"] = "hmfp8",
    attention_bits: int = 4,
    ffn_bits: int = 4,
    head_bits: int = 4,
) -> ComponentGraph:
    """Build single-bucket dynamic active-prefix OmniVoice CFG denoiser with batched CFG windows."""
    cfg.validate_sequence_length(capacity)
    if kv_precision not in ("hmfp8", "float16"):
        raise ValueError("kv_precision must be 'hmfp8' or 'float16'")
    if cfg.audio_vocab_size > 2048:
        raise ValueError("Dynamic head packing requires audio_vocab_size <= 2048 for exact FP16 IDs")
    for bits_name, value in (("attention_bits", attention_bits), ("ffn_bits", ffn_bits), ("head_bits", head_bits)):
        if value not in (4, 8):
            raise ValueError(f"{bits_name} must be 4 or 8")

    default_win = gcd(capacity, 512) if kv_precision == "hmfp8" else gcd(capacity, 256)
    if kv_precision == "hmfp8" and default_win < 256:
        default_win = capacity
    qw = default_win if qkv_window is None else qkv_window
    pw = default_win if post_window is None else post_window
    hw = default_win if head_window is None else head_window
    for w_name, win in (("qkv_window", qw), ("post_window", pw), ("head_window", hw)):
        if type(win) is not int or win <= 0 or capacity % win:
            raise ValueError(f"{w_name}={win} must positively divide capacity={capacity}")

    heads, dim, width = cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size
    default_tiles, default_head_tile = preferred_static_attention_config(heads, dim, capacity=capacity)
    resolved_tiles = default_tiles if attention_tiles is None else attention_tiles
    resolved_head_tile = default_head_tile if head_tile is None else head_tile

    inputs = {
        "input_embeds": tir.TensorSpec((2, capacity, width)),
        "attention_mask": tir.TensorSpec((2, 1, 1, capacity)),
        "target_indices": tir.TensorSpec((2, capacity), "int32"),
        "guidance_scale": tir.TensorSpec((1, 1, 1, cfg.logit_vocab_size)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {
        "token_ids": tir.TensorSpec((1, capacity, cfg.num_audio_codebook), "int32"),
        "confidence": tir.TensorSpec((1, capacity, cfg.num_audio_codebook)),
        "audio_logits": tir.TensorSpec((1, capacity, cfg.num_audio_codebook, cfg.logit_vocab_size)),
    }

    builder = GraphBuilder(head_bits)
    graph = tir.GraphBuilder(inputs)
    input_embeds, attention_mask, target_indices, guidance_scale, active_tokens = graph.inputs

    cos_buf = graph.buffer(tir.TensorSpec((1, 1, capacity, dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, 1, capacity, dim)), name="rope_sin_workspace")
    graph.call(
        builder.stage(OmniVoiceRopeStage(cfg, capacity), prefix=""),
        active_tokens,
        outputs=(graph.view(cos_buf, (1, 1, capacity, dim)), graph.view(sin_buf, (1, 1, capacity, dim))),
    )

    mask_0 = graph.buffer(tir.TensorSpec((1, 1, 1, capacity)), name="mask_row0_workspace")
    mask_1 = graph.buffer(tir.TensorSpec((1, 1, 1, capacity)), name="mask_row1_workspace")
    graph.call(
        builder.stage(SplitMaskRows(), prefix=""),
        attention_mask,
        outputs=(graph.view(mask_0, (1, 1, 1, capacity)), graph.view(mask_1, (1, 1, 1, capacity))),
    )

    state_shape = (1, capacity, 2, width)
    state = graph.buffer(tir.TensorSpec(state_shape), name="state_workspace")
    resid = graph.buffer(tir.TensorSpec(state_shape), name="resid_workspace")

    pack_stage = builder.stage(PackCFGRowsWindow(qw, width), prefix="")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=capacity // qw, tile=qw) as window:
            graph.call(
                pack_stage,
                graph.view(input_embeds, (2, qw, width), axis=1, index=window),
                outputs=(graph.view(state, (1, qw, 2, width), axis=1, index=window),),
                layer=layer,
            )

    qkv_shape = (1, heads, capacity, dim)
    qkv_0 = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision=kv_precision), ("query0", "key0", "value0"), strict=True
        )
    )
    qkv_1 = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision=kv_precision), ("query1", "key1", "value1"), strict=True
        )
    )
    context_0 = graph.buffer(tir.TensorSpec(qkv_shape), name="context0")
    context_1 = graph.buffer(tir.TensorSpec(qkv_shape), name="context1")
    attention = builder.stage(
        StaticAttentionStage(tiles=resolved_tiles, head_tile=resolved_head_tile),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_cfg_pair(
        src: Any,
        dst: Any,
        indices: Sequence[int],
        layer: Any,
    ) -> None:
        qkv_stage = builder.stage(
            OmniVoiceWindowQKV(cfg, qw, bits=attention_bits, kv_precision=kv_precision),
            prefix="llm.layers",
            indices=indices,
        )
        post_stage = builder.stage(
            OmniVoiceWindowPost(cfg, pw, attention_bits=attention_bits, ffn_bits=ffn_bits),
            prefix="llm.layers",
            indices=indices,
        )
        with graph.when_nonzero(active_tokens):
            with graph.loop(active_tokens, capacity=capacity // qw, tile=qw) as window:
                qkv_views = tuple(
                    graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in (*qkv_0, *qkv_1)
                )
                graph.call(
                    qkv_stage,
                    graph.view(src, (1, qw, 2, width), axis=1, index=window),
                    graph.view(cos_buf, (1, 1, qw, dim), axis=2, index=window),
                    graph.view(sin_buf, (1, 1, qw, dim), axis=2, index=window),
                    outputs=qkv_views,
                    layer=layer,
                )
            graph.call(
                attention,
                *qkv_0,
                mask_0,
                active_tokens,
                outputs=(graph.view(context_0, qkv_shape),),
                layer=layer,
            )
            graph.call(
                attention,
                *qkv_1,
                mask_1,
                active_tokens,
                outputs=(graph.view(context_1, qkv_shape),),
                layer=layer,
            )
            with graph.loop(active_tokens, capacity=capacity // pw, tile=pw) as window:
                graph.call(
                    post_stage,
                    graph.view(src, (1, pw, 2, width), axis=1, index=window),
                    graph.view(context_0, (1, heads, pw, dim), axis=2, index=window),
                    graph.view(context_1, (1, heads, pw, dim), axis=2, index=window),
                    outputs=(graph.view(dst, (1, pw, 2, width), axis=1, index=window),),
                    layer=layer,
                )

    pairs = cfg.num_hidden_layers // 2
    if pairs:
        with graph.loop(pairs) as layer:
            emit_cfg_pair(state, resid, range(0, pairs * 2, 2), layer)
            emit_cfg_pair(resid, state, range(1, pairs * 2, 2), layer)
    final_state = state
    if cfg.num_hidden_layers % 2:
        with graph.loop(1) as layer:
            emit_cfg_pair(state, resid, (cfg.num_hidden_layers - 1,), layer)
        final_state = resid

    normed_0 = graph.buffer(tir.TensorSpec((1, capacity, width)), name="normed0_workspace")
    normed_1 = graph.buffer(tir.TensorSpec((1, capacity, width)), name="normed1_workspace")
    norm_stage = builder.stage(OmniVoiceWindowNorm(cfg, hw), prefix="")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=capacity // hw, tile=hw) as window:
            graph.call(
                norm_stage,
                graph.view(final_state, (1, hw, 2, width), axis=1, index=window),
                outputs=(
                    graph.view(normed_0, (1, hw, width), axis=1, index=window),
                    graph.view(normed_1, (1, hw, width), axis=1, index=window),
                ),
                layer=layer,
            )

    selected_buf = graph.buffer(tir.TensorSpec((2, capacity, width)), name="selected_workspace")
    graph.call(
        builder.stage(OmniVoiceGatherTargets(cfg, capacity), prefix=""),
        normed_0,
        normed_1,
        target_indices,
        outputs=(graph.view(selected_buf, (2, capacity, width)),),
    )

    meta_width = ((2 * cfg.num_audio_codebook + 127) // 128) * 128
    meta_buf = graph.buffer(tir.TensorSpec((1, capacity, meta_width)), name="head_meta_workspace")
    logits_buf = graph.buffer(outputs["audio_logits"], name="audio_logits_workspace")
    head_stage = builder.stage(OmniVoiceWindowHead(cfg, hw, head_bits=head_bits, meta_width=meta_width), prefix="")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=capacity // hw, tile=hw) as window:
            graph.call(
                head_stage,
                graph.view(selected_buf, (2, hw, width), axis=1, index=window),
                guidance_scale,
                outputs=(
                    graph.view(meta_buf, (1, hw, meta_width), axis=1, index=window),
                    graph.view(
                        logits_buf,
                        (1, hw, cfg.num_audio_codebook, cfg.logit_vocab_size),
                        axis=1,
                        index=window,
                    ),
                ),
                layer=layer,
            )

    token_ids, confidence = graph.call(
        builder.stage(OmniVoiceHeadUnpack(cfg.num_audio_codebook), prefix=""),
        meta_buf,
        outputs=2,
    )

    program = graph.build({"token_ids": token_ids, "confidence": confidence, "audio_logits": logits_buf})
    return builder.finish(f"denoiser_dynamic_{capacity}", "denoiser", program, inputs, outputs)
