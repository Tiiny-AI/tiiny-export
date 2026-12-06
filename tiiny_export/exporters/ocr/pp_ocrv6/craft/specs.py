"""SDK-free native component and shared-weight build-group declarations for PP-OCRv6."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import PPOCRv6RecExporterConfig


def build_component_specs(cfg: PPOCRv6RecExporterConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="text_recognition",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=width) for width in cfg.widths),
        ),
    ]


def build_groups(
    cfg: PPOCRv6RecExporterConfig,
    *,
    export_fn: Callable[..., Any],
    int8: bool = False,
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="text_recognition",
            components=("text_recognition",),
            export_fn=export_fn,
            params={
                "widths": cfg.widths,
                "height": cfg.height,
                "batch_size": cfg.batch_size,
                "int8": int8,
            },
            checkpoint_configs=("config.json",),
        ),
    ]
