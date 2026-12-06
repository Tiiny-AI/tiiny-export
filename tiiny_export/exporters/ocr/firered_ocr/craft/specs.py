"""SDK-free native component and shared-weight build-group declarations for FireRed-OCR."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import FireRedOCRConfig


def build_component_specs(cfg: FireRedOCRConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="vision_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=image_size) for image_size in cfg.image_sizes),
        ),
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=seq_len) for seq_len in cfg.input_sequence_lengths),
        ),
    ]


def build_groups(
    cfg: FireRedOCRConfig,
    *,
    export_fn: Callable[..., Any],
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="vision_encoder",
            components=("vision_encoder",),
            export_fn=export_fn,
            params={
                "components": ("vision_encoder",),
                "image_sizes": cfg.image_sizes,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=export_fn,
            params={
                "components": ("llm",),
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
