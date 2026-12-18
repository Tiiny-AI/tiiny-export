"""Unified native Craft graph dispatcher for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import CraftGraphSpec

from .config import MossCraftConfig
from .encoder import build_moss_encoder_spec
from .llm import build_moss_llm_spec


def build_moss_transcribe_diarize_graph(
    *,
    model_name: str,
    component: str,
    spec: BucketSpec,
    cfg: MossCraftConfig,
    context_length: int = 8192,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    seq = int(spec.params["seq_len"])
    if component == "encoder_transformer":
        return build_moss_encoder_spec(
            cfg.audio,
            positions=seq,
            graph_name=f"{model_name}_whisper_transformer_{seq}",
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
        )
    if component == "llm":
        return build_moss_llm_spec(
            cfg.llm,
            bucket=spec.key,
            graph_name=f"{model_name}_llm_{context_length}_{seq}",
            sequence_length=seq,
            context_length=context_length,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
            cache_hmfp=cache_hmfp,
        )
    raise KeyError(f"Unknown MOSS-Transcribe-Diarize Craft component: {component}")
