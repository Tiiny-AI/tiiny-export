"""SDK-free native component and shared-weight build-group declarations for Unlimited-SVG."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import UnlimitedSVGConfig


def build_component_specs(cfg: UnlimitedSVGConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="sam_encoder",
            kind="craft",
            buckets=tuple(BucketSpec(key=str(size)) for size in cfg.image_sizes),
        ),
        ComponentSpec(
            name="clip_projector",
            kind="craft",
            buckets=tuple(BucketSpec(key=str(size)) for size in cfg.image_sizes),
        ),
        ComponentSpec(
            name="text_encoder",
            kind="craft",
            buckets=tuple(BucketSpec(key=seq_len) for seq_len in cfg.input_sequence_lengths),
        ),
    ]


def build_groups(
    cfg: UnlimitedSVGConfig,
    *,
    export_fn: Callable[..., Any],
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="sam_encoder",
            components=("sam_encoder",),
            export_fn=export_fn,
            params={
                "components": ("sam_encoder",),
                "image_sizes": cfg.image_sizes,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="clip_projector",
            components=("clip_projector",),
            export_fn=export_fn,
            params={
                "components": ("clip_projector",),
                "image_sizes": cfg.image_sizes,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=export_fn,
            params={
                "components": ("text_encoder",),
                "context_length": cfg.context_length,
                "input_sequence_lengths": cfg.input_sequence_lengths,
                "expected_num_layers": cfg.llm_layers,
                "cache_hmfp": True,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
    ]
