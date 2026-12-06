"""Nemotron 3 Embedding native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    format_graph_name,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .graph import Nemotron3EmbeddingGraph, Nemotron3EmbeddingPrecision
from .model import Nemotron3EmbeddingCraftConfig


class Nemotron3EmbeddingCraftPipeline(TextCraftPipeline):
    """Declare Nemotron 3 Embedding multi-bucket bidirectional graphs and embedding lookup."""

    component_name: str = "text_encoder"

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        input_sequence_lengths: Sequence[int] = (1024, 2048, 4096),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        expected_num_layers: int | None = None,
        expected_hidden_size: int | None = None,
    ) -> None:
        lengths = tuple(int(length) for length in input_sequence_lengths)
        super().__init__(
            model_dir=model_dir,
            model_name=model_name,
            context_length=max(lengths) if lengths else 4096,
            input_sequence_lengths=lengths,
            int8=int8,
            quant_groups=quant_groups,
            cache_hmfp=False,
            expected_num_layers=expected_num_layers,
        )
        self.expected_hidden_size = expected_hidden_size

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "model_name": self.model_name,
            "input_sequence_lengths": list(self.input_sequence_lengths),
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "expected_num_layers": self.expected_num_layers,
            "expected_hidden_size": self.expected_hidden_size,
        }

    def graph_name(self, sequence_length: int) -> str:
        return format_graph_name(self.model_name, self.component_name, f"s{sequence_length}")

    @cached_property
    def config(self) -> Nemotron3EmbeddingCraftConfig:
        cfg = Nemotron3EmbeddingCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        if self.expected_hidden_size is not None and cfg.hidden_size != self.expected_hidden_size:
            raise ValueError(f"checkpoint has hidden_size={cfg.hidden_size}, expected {self.expected_hidden_size}")
        return cfg

    @cached_property
    def precision(self) -> Nemotron3EmbeddingPrecision:
        return Nemotron3EmbeddingPrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=False
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=False,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        graph = Nemotron3EmbeddingGraph(self.config, sequence_length, self.precision)
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=graph.definition.program,
            registry=graph.definition.weight_registry,
            compile_options=self.compile_options(),
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source=f"{self.config.checkpoint_prefix}embed_tokens.weight",
        )


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    input_sequence_lengths: tuple[int, ...] = (1024, 2048, 4096),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    expected_num_layers: int | None = None,
    expected_hidden_size: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize Nemotron 3 Embedding's CraftBundle; the main pipeline owns publication."""
    pipeline = Nemotron3EmbeddingCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        expected_num_layers=expected_num_layers,
        expected_hidden_size=expected_hidden_size,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(
        Nemotron3EmbeddingCraftPipeline,
        argv=argv,
        sequence_lengths=(1024, 2048, 4096),
        context_length=None,
        supports_cache_hmfp=False,
    )


if __name__ == "__main__":
    main()
