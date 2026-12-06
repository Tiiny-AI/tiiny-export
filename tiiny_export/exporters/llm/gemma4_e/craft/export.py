"""Gemma4-E native Craft pipeline built on TextCraftPipeline."""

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
from tiiny_export.exporters.common.craft.gemma4_vision import (
    export_gemma4_vision_craft_bundle as export_vision_craft_bundle,  # noqa: F401
)

from .graph import Gemma4EGraph, Gemma4EPrecision
from .model import Gemma4ECraftConfig


class Gemma4ECraftPipeline(TextCraftPipeline):
    """Declare Gemma4-E shared-KV text decoder buckets and scaled lookup tables."""

    @cached_property
    def config(self) -> Gemma4ECraftConfig:
        cfg = Gemma4ECraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Gemma4EPrecision:
        return Gemma4EPrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            loop_layout=None,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        graph = Gemma4EGraph(self.config, sequence_length, self.context_length, self.precision)
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=graph.build_program(),
            registry=graph.weight_registry(),
            compile_options=self.compile_options(),
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        cfg = self.config
        return {
            **token_embedding_asset(
                vocab_size=cfg.vocab_size,
                hidden_size=cfg.hidden_size,
                source=f"{cfg.checkpoint_prefix}.embed_tokens.weight",
                scale=cfg.hidden_size**0.5,
            ),
            "per_layer_embedding.safetensors": LookupAsset(
                source=f"{cfg.checkpoint_prefix}.embed_tokens_per_layer.weight",
                shape=(cfg.vocab_size_per_layer_input, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input),
                scale=cfg.hidden_size_per_layer_input**0.5,
            ),
        }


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
    cache_hmfp: bool = False,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize Gemma4-E's CraftBundle; the main pipeline owns publication."""
    pipeline = Gemma4ECraftPipeline(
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
    return run_pipeline_debug_cli(Gemma4ECraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
