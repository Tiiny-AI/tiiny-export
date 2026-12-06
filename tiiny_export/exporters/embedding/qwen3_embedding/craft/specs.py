"""SDK-free declarations for the native Qwen3 Embedding text encoder and build group."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import Qwen3EmbeddingConfig


def build_component_specs(cfg: Qwen3EmbeddingConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="text_encoder",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=cfg.input_sequence_length),),
        ),
    ]


def build_groups(
    cfg: Qwen3EmbeddingConfig, *, export_fn: Callable, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=export_fn,
            params=dict(
                context_length=cfg.context_length,
                input_sequence_lengths=(cfg.input_sequence_length,),
                cache_hmfp=True,
                expected_num_layers=cfg.llm_layers,
                int8=int8,
                quant_groups=quant_groups,
            ),
            checkpoint_configs=("config.json",),
        )
    ]
