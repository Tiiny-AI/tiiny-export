"""GPT-OSS native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from .graph import GptOssGraph, GptOssPrecision
from .model import GptOssCraftConfig
from .weights import GptOssWeightResolver


class GptOssCraftPipeline(TextCraftPipeline):
    """Declare GPT-OSS prefill/decode graphs, custom MoE resolver, and embedding lookup."""

    def __init__(self, *, merge_blocks: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.merge_blocks = bool(merge_blocks)

    def worker_kwargs(self) -> dict[str, Any]:
        return {**super().worker_kwargs(), "merge_blocks": self.merge_blocks}

    @cached_property
    def config(self) -> GptOssCraftConfig:
        cfg = GptOssCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> GptOssPrecision:
        return GptOssPrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        graph = GptOssGraph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            merge_blocks=self.merge_blocks,
        )
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=graph.build_program(),
            registry=graph.weight_registry(),
            compile_options=self.compile_options(),
        )

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> GptOssWeightResolver:
        del weight_group
        return GptOssWeightResolver(
            self.model_dir,
            registry,
            bits=self.precision.moe_weights,
            cache_dir=params_cache_dir,
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(vocab_size=self.config.vocab_size, hidden_size=self.config.hidden_size)


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int,
    input_sequence_lengths: tuple[int, ...] = (256, 1),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    merge_blocks: bool = False,
    debug_dir: str | None = None,
):
    """Build and materialize GPT-OSS's CraftBundle; the main pipeline owns publication."""
    pipeline = GptOssCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
        merge_blocks=merge_blocks,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(GptOssCraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
