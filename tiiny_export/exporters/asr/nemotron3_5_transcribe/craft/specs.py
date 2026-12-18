"""SDK-free Craft component specs and build groups for Nemotron-3.5-Transcribe."""

from __future__ import annotations

from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization, resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    GRAPH_COMPONENTS,
    TranscribeConfig,
    build_cpu_onnx_and_runtime_specs,
    component_lengths,
)


ALL_TRANSCRIBE_COMPONENTS: tuple[str, ...] = (
    "asr_encoder",
    "diar_encoder",
    "diar_streaming",
    "fusion",
    "timestamp_head",
    "llm",
)
_ATTENTION_COMPONENTS: tuple[str, ...] = (
    "asr_encoder",
    "diar_encoder",
    "diar_streaming",
    "timestamp_head",
    "llm",
)
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.nemotron3_5_transcribe.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
    moe_bits: int = 4,
) -> dict[str, dict[str, int]]:
    """Resolve Nemotron-3.5-Transcribe SSFP weights/activations (verified default: W8A8, MoE W4A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    groups = dict(quant_groups or {})
    moe_group = {"moe": groups.pop("moe")} if "moe" in groups else None
    moe_overrides = resolve_weight_groups(moe_group, allowed=("moe",))
    resolved = resolve_component_quantization(
        components=ALL_TRANSCRIBE_COMPONENTS,
        attention_components=_ATTENTION_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=groups or None,
    )
    resolved["llm"]["moe_bits"] = moe_overrides.get("moe", int(moe_bits))
    return resolved


def build_component_specs(cfg: TranscribeConfig) -> list[ComponentSpec]:
    def buckets(kind: str) -> tuple[BucketSpec, ...]:
        return tuple(
            BucketSpec(key=length, params={"input_sequence_length": length})
            for length in component_lengths(cfg, kind)
        )

    craft_specs = [
        ComponentSpec(
            name=kind,
            kind="craft",
            export_fn=None,
            buckets=buckets(kind),
        )
        for kind in GRAPH_COMPONENTS
    ]
    return [*craft_specs, *build_cpu_onnx_and_runtime_specs()]


def build_groups(
    cfg: TranscribeConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    moe_bits: int = 4,
) -> list[CraftBuildGroup]:
    quantization_options(
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
        moe_bits=moe_bits,
    )
    return [
        CraftBuildGroup(
            name=kind,
            components=(kind,),
            export_fn=_export_bundle,
            params={
                "components": (kind,),
                "buckets": {kind: list(component_lengths(cfg, kind))},
                "context_length": cfg.context_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
                "moe_bits": moe_bits,
            },
            checkpoint_configs=("config.json",),
        )
        for kind in GRAPH_COMPONENTS
    ]
