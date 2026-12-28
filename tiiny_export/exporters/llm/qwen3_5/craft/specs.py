"""SDK-free declarations for the native LLM and its shared-weight build group."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft_vision_specs import (
    build_qwen_vision_group,
    dynamic_vision_component_spec,
)

from ..specs import Qwen3_5Config


def build_component_specs(cfg: Qwen3_5Config) -> list[ComponentSpec]:
    specs = [
        dynamic_vision_component_spec(),
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=length) for length in cfg.input_sequence_lengths),
        ),
    ]
    if cfg.mtp_enabled:
        specs.append(
            ComponentSpec(
                name="mtp",
                kind="craft",
                export_fn=None,
                buckets=tuple(BucketSpec(key=length) for length in cfg.mtp_sequence_lengths),
            )
        )
        specs.append(
            ComponentSpec(
                name="gdn_commit",
                kind="craft",
                export_fn=None,
                buckets=(BucketSpec(key=cfg.verify_sequence_length),),
            )
        )
    return specs


def build_groups(
    cfg: Qwen3_5Config,
    *,
    export_fn: Callable,
    vision_export_fn: Callable | None = None,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    groups = []
    if vision_export_fn is not None:
        groups.append(
            build_qwen_vision_group(
                image_sizes=cfg.image_sizes,
                export_fn=vision_export_fn,
                int8=int8,
                quant_groups=quant_groups,
            )
        )
    llm_params = dict(
        context_length=cfg.context_length,
        input_sequence_lengths=cfg.input_sequence_lengths,
        cache_hmfp=True,
        expected_num_layers=cfg.llm_layers,
        int8=int8,
        quant_groups=quant_groups,
    )
    components: tuple[str, ...] = ("llm",)
    if cfg.mtp_enabled:
        components = ("llm", "mtp", "gdn_commit")
        llm_params["mtp_num_draft_tokens"] = cfg.mtp_num_draft_tokens
        llm_params["mtp_sequence_lengths"] = cfg.mtp_sequence_lengths
    groups.append(
        CraftBuildGroup(
            name="llm",
            components=components,
            export_fn=export_fn,
            params=llm_params,
            checkpoint_configs=("config.json",),
        )
    )
    return groups
