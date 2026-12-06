"""SDK-free declarations for the native LLM and its shared-weight build group."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import Ministral3Config


def build_component_specs(cfg: Ministral3Config) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=length) for length in cfg.input_sequence_lengths),
        ),
    ]


def build_groups(
    cfg: Ministral3Config, *, export_fn: Callable, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=export_fn,
            params=dict(
                context_length=cfg.context_length,
                input_sequence_lengths=cfg.input_sequence_lengths,
                cache_hmfp=True,
                expected_num_layers=cfg.llm_layers,
                int8=int8,
                quant_groups=quant_groups,
            ),
            checkpoint_configs=("config.json",),
        )
    ]
