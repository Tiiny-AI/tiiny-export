"""SDK-free declarations for Qwen3-VL Embedding native LLM and shared-weight build group."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft_vision_specs import (
    build_qwen_vision_group,
    dynamic_vision_component_spec,
)

from ..specs import Qwen3VLEmbeddingConfig


def build_llm_craft_spec(cfg: Qwen3VLEmbeddingConfig) -> ComponentSpec:
    return ComponentSpec(
        name="llm",
        kind="craft",
        export_fn=None,
        buckets=tuple(BucketSpec(key=length) for length in cfg.input_sequence_lengths),
    )


def build_component_specs(cfg: Qwen3VLEmbeddingConfig) -> list[ComponentSpec]:
    return [dynamic_vision_component_spec(), build_llm_craft_spec(cfg)]


def build_groups(
    cfg: Qwen3VLEmbeddingConfig,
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
                patch_size=cfg.vision_patch_size,
                merge_size=cfg.vision_spatial_merge_size,
                bucket_visual_tokens=cfg.vision_bucket_visual_tokens,
                expected_num_layers=cfg.vision_layers,
                int8=int8,
                quant_groups=quant_groups,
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
                "expected_num_layers": cfg.llm_layers,
                "cache_hmfp": True,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        )
    )
    return groups
