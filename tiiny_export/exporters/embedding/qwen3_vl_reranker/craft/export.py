"""Qwen3-VL Reranker native Craft pipeline built on TextCraftPipeline."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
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
from tiiny_export.exporters.common.craft.qwen_vision import export_vision_craft_bundle  # noqa: F401

from .graph import Qwen3VLRerankerGraph, Qwen3VLRerankerPrecision
from .model import Qwen3VLRerankerCraftConfig


class Qwen3VLRerankerCraftPipeline(TextCraftPipeline):
    """Declare Qwen3-VL Reranker text decoder buckets and embedding lookup."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int,
        input_sequence_lengths: tuple[int, ...] = (512,),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
        true_token_id: int | None = None,
        false_token_id: int | None = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            model_name=model_name,
            context_length=context_length,
            input_sequence_lengths=input_sequence_lengths,
            int8=int8,
            quant_groups=quant_groups,
            cache_hmfp=cache_hmfp,
            expected_num_layers=expected_num_layers,
        )
        self.true_token_id = true_token_id
        self.false_token_id = false_token_id

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "true_token_id": self.true_token_id,
            "false_token_id": self.false_token_id,
        }

    @cached_property
    def config(self) -> Qwen3VLRerankerCraftConfig:
        cfg = Qwen3VLRerankerCraftConfig.from_model_dir(
            self.model_dir,
            true_token_id=self.true_token_id,
            false_token_id=self.false_token_id,
        )
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen3VLRerankerPrecision:
        return Qwen3VLRerankerPrecision.from_quant(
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
        built = Qwen3VLRerankerGraph(self.config, sequence_length, self.context_length, self.precision).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(),
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="model.language_model.embed_tokens.weight",
        )


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int = 16384,
    input_sequence_lengths: tuple[int, ...] = (512,),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    true_token_id: int | None = None,
    false_token_id: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize Qwen3-VL Reranker's CraftBundle; the main pipeline owns publication."""
    pipeline = Qwen3VLRerankerCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
        true_token_id=true_token_id,
        false_token_id=false_token_id,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(
        Qwen3VLRerankerCraftPipeline,
        argv=argv,
        sequence_lengths=(512,),
        context_length=16384,
    )


if __name__ == "__main__":
    main()
