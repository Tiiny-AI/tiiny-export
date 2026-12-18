"""Unified native Craft graph dispatcher for Whisper-large-v3-turbo."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import CraftGraphSpec, format_graph_name

from .config import WhisperCraftConfig
from .decoder import build_whisper_decoder_spec
from .encoder import build_whisper_encoder_spec


def build_whisper_graph(
    *,
    model_name: str,
    component: str,
    spec: BucketSpec,
    cfg: WhisperCraftConfig,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    seq = int(spec.params["seq_len"])
    if component == "encoder":
        return build_whisper_encoder_spec(
            cfg,
            graph_name=format_graph_name(model_name, "encoder", str(seq)),
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            act_bits=act_bits,
        )
    if component == "decoder":
        return build_whisper_decoder_spec(
            cfg,
            bucket=spec.key,
            graph_name=format_graph_name(model_name, f"decoder_{cfg.cache_length}", str(seq)),
            sequence_length=seq,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
            cache_hmfp=cache_hmfp,
        )
    raise KeyError(f"Unknown Whisper Craft component: {component}")
