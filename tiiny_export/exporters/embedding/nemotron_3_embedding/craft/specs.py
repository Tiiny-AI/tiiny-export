"""SDK-free declarations for the native Nemotron 3 Embedding encoder and build group."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import Nemotron3EmbeddingConfig


def build_component_specs(cfg: Nemotron3EmbeddingConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="text_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=length) for length in cfg.input_sequence_lengths),
        ),
    ]


def build_groups(
    cfg: Nemotron3EmbeddingConfig, *, export_fn: Callable, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    return [
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=export_fn,
            params=dict(
                input_sequence_lengths=cfg.input_sequence_lengths,
                expected_num_layers=cfg.llm_layers,
                expected_hidden_size=cfg.hidden_size,
                int8=int8,
                quant_groups=quant_groups,
            ),
            checkpoint_configs=("config.json",),
        )
    ]
