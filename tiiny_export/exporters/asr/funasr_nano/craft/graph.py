"""Unified native Craft graph dispatcher for Fun-ASR-Nano."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import CraftGraphSpec, format_graph_name

from .config import FunASRNanoCraftConfig
from .encoder import build_funasr_nano_encoder_spec
from .llm import build_funasr_nano_llm_spec


def build_funasr_nano_graph(
    *,
    model_name: str,
    component: str,
    spec: BucketSpec,
    cfg: FunASRNanoCraftConfig,
    context_length: int = 8192,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    seq = int(spec.params["seq_len"])
    if component == "audio_encoder":
        return build_funasr_nano_encoder_spec(
            cfg.encoder,
            bucket=spec.key,
            graph_name=format_graph_name(model_name, "audio_encoder", str(seq)),
            seq_len=seq,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
        )
    if component == "llm":
        return build_funasr_nano_llm_spec(
            cfg.llm,
            bucket=spec.key,
            graph_name=format_graph_name(model_name, f"llm_{context_length}", str(seq)),
            sequence_length=seq,
            context_length=context_length,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
            cache_hmfp=cache_hmfp,
        )
    raise KeyError(f"Unknown Fun-ASR-Nano Craft component: {component}")
