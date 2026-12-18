"""Unified native Craft graph dispatcher for Nemotron-3.5-Transcribe-30B-A4B."""

from __future__ import annotations

from typing import Any

from tiiny_export.exporters.common.craft import CraftGraphSpec

from .audio import build_audio_encoder_spec, build_fusion_spec, build_timestamp_head_spec
from .llm import build_nemotron_transcribe_llm_spec


def build_nemotron_transcribe_graph(
    *,
    model_name: str,
    component: str,
    length: int | str,
    metadata: dict[str, Any] | None = None,
    timestamp_config: dict[str, Any] | None = None,
    context_length: int = 65536,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    head_bits: int | None = None,
    act_bits: int = 8,
    moe_bits: int = 4,
) -> CraftGraphSpec:
    attn_b = bits if attention_bits is None else attention_bits
    ffn_b = bits if ffn_bits is None else ffn_bits
    head_b = bits if head_bits is None else head_bits
    if component == "llm":
        seq = int(length)
        profile = "llm_mtp_verify" if seq == 2 else "llm_prefill"
        name = f"{model_name}_{profile}_{context_length}_{seq}"
        return build_nemotron_transcribe_llm_spec(
            metadata,
            sequence_length=seq,
            context_length=context_length,
            graph_name=name,
            mamba_bits=bits,
            attn_bits=attn_b,
            moe_bits=moe_bits,
            shared_bits=ffn_b,
            head_bits=head_b,
            act_bits=act_bits,
        )

    seq = int(length)
    name = f"{model_name}_{component}_{seq}"
    if component == "asr_encoder":
        return build_audio_encoder_spec(
            metadata,
            kind="asr_encoder",
            length=seq,
            graph_name=name,
            bits=bits,
            attention_bits=attn_b,
            ffn_bits=ffn_b,
            act_bits=act_bits,
        )
    if component == "diar_encoder":
        return build_audio_encoder_spec(
            metadata,
            kind="diar_encoder",
            length=seq,
            graph_name=name,
            bits=bits,
            attention_bits=attn_b,
            ffn_bits=ffn_b,
            act_bits=act_bits,
        )
    if component == "diar_streaming":
        return build_audio_encoder_spec(
            metadata,
            kind="diar_streaming",
            length=seq,
            graph_name=name,
            bits=bits,
            attention_bits=attn_b,
            ffn_bits=ffn_b,
            act_bits=act_bits,
            streaming=True,
        )
    if component == "fusion":
        return build_fusion_spec(metadata, length=seq, graph_name=name, bits=bits, act_bits=act_bits)
    if component == "timestamp_head":
        return build_timestamp_head_spec(
            timestamp_config,
            length=seq,
            graph_name=name,
            bits=bits,
            attention_bits=attn_b,
            ffn_bits=ffn_b,
            head_bits=head_b,
            act_bits=act_bits,
        )
    raise KeyError(f"Unsupported component: {component}")
