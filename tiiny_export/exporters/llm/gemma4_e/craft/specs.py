"""SDK-free native component and shared-weight build-group declarations."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft_vision_specs import (
    dynamic_vision_build_group,
    dynamic_vision_component_spec,
)

from ..specs import Gemma4Config


def build_component_specs(*, cfg: Gemma4Config) -> list[ComponentSpec]:
    return [
        dynamic_vision_component_spec(),
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=length) for length in cfg.input_sequence_lengths),
        ),
    ]


def build_groups(
    cfg: Gemma4Config,
    *,
    export_fn: Callable,
    vision_export_fn: Callable | None = None,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    groups = []
    if vision_export_fn is not None:
        groups.append(
            dynamic_vision_build_group(
                export_fn=vision_export_fn,
                params={
                    "max_soft_tokens": 140,
                    "int8": int8,
                    "quant_groups": quant_groups,
                },
            )
        )
    groups.append(
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=export_fn,
            params={
                "context_length": cfg.context_length,
                "input_sequence_lengths": cfg.input_sequence_lengths,
                # Shared-KV publisher stages trigger HMCC auto_hmfp_cache with decode.axis=-1 when llm_opt=True.
                "cache_hmfp": False,
                "expected_num_layers": cfg.llm_layers,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        )
    )
    return groups
