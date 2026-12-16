"""Craft graph builders for Fun-CosyVoice3 RL components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import CraftGraphSpec, format_graph_name

from .config import CosyVoice3CraftConfig
from .flow import build_cosyvoice3_flow_spec
from .hift import build_cosyvoice3_hift_spec
from .language import build_cosyvoice3_language_spec


def build_language(
    *,
    model_name: str,
    craft_cfg: CosyVoice3CraftConfig,
    spec: BucketSpec,
    language_context_length: int,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    length = int(spec.params["length"])
    return build_cosyvoice3_language_spec(
        craft_cfg.language,
        bucket=spec.key,
        graph_name=format_graph_name(model_name, "language", f"{language_context_length}_{length}"),
        sequence_length=length,
        context_length=language_context_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        act_bits=quant_bits["act_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_flow(
    *,
    model_name: str,
    craft_cfg: CosyVoice3CraftConfig,
    spec: BucketSpec,
    flow_cache_length: int | None,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    frames = int(spec.params["frames"])
    return build_cosyvoice3_flow_spec(
        craft_cfg.flow,
        bucket=spec.key,
        graph_name=format_graph_name(model_name, "flow_10step", str(frames)),
        frames=frames,
        capacity=flow_cache_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        use_flash_attention=True,
    )


def build_hift(
    *,
    model_name: str,
    craft_cfg: CosyVoice3CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    frames = int(spec.params["frames"])
    return build_cosyvoice3_hift_spec(
        craft_cfg.hift,
        bucket=spec.key,
        graph_name=format_graph_name(model_name, "hift", str(frames)),
        frames=frames,
        head_bits=quant_bits["bits"],
        act_bits=quant_bits["act_bits"],
    )
