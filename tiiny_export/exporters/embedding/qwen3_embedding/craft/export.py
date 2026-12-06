"""Qwen3 Embedding native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .graph import Qwen3EmbeddingGraph, Qwen3EmbeddingPrecision
from .model import Qwen3EmbeddingCraftConfig


class Qwen3EmbeddingCraftPipeline(TextCraftPipeline):
    """Declare Qwen3 Embedding prefill graph, compile options, and embedding lookup."""

    component_name: str = "text_encoder"

    @cached_property
    def config(self) -> Qwen3EmbeddingCraftConfig:
        cfg = Qwen3EmbeddingCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen3EmbeddingPrecision:
        return Qwen3EmbeddingPrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        graph = Qwen3EmbeddingGraph(self.config, sequence_length, self.context_length, self.precision)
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
    context_length: int = 8192,
    input_sequence_lengths: tuple[int, ...] = (512,),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize Qwen3 Embedding's CraftBundle; the main pipeline owns publication."""
    pipeline = Qwen3EmbeddingCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(
        Qwen3EmbeddingCraftPipeline,
        argv=argv,
        sequence_lengths=(512,),
        context_length=8192,
    )


if __name__ == "__main__":
    main()
