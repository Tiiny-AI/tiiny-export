"""Unified native Craft graph dispatcher for Qwen3-ASR and Qwen3-ForcedAligner."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import CraftGraphSpec, format_graph_name

from .config import Qwen3ASRCraftConfig
from .encoder import build_qwen3_asr_encoder_spec
from .llm import build_qwen3_asr_llm_spec


def build_qwen3_asr_graph(
    *,
    model_name: str,
    component: str,
    spec: BucketSpec,
    cfg: Qwen3ASRCraftConfig,
    context_length: int = 8192,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
    lm_head_key: str = "thinker.lm_head.weight",
    out_features: int | None = None,
    all_logits: bool = False,
) -> CraftGraphSpec:
    seq = int(spec.params["seq_len"])
    if component == "encoder":
        return build_qwen3_asr_encoder_spec(
            cfg.encoder,
            bucket=spec.key,
            graph_name=format_graph_name(model_name, "encoder", str(seq)),
            seq_len=seq,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            head_bits=head_bits,
            act_bits=act_bits,
        )
    if component == "llm":
        return build_qwen3_asr_llm_spec(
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
            lm_head_key=lm_head_key,
            out_features=out_features,
            all_logits=all_logits,
        )
    raise KeyError(f"Unknown Qwen3-ASR Craft component: {component}")
