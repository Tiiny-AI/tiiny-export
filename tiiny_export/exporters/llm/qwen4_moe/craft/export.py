"""Qwen4-MoE native Craft pipeline built on TextCraftPipeline."""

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
from tiiny_export.exporters.common.craft.qwen_vision import export_vision_craft_bundle  # noqa: F401

from .graph import Qwen4MoeGraph, Qwen4MoePrecision
from .model import Qwen4MoeCraftConfig
from .weights import Qwen4MoeWeightResolver


BLOCK_NAMES = {
    "Qwen4MoeStreamExpand": "stream_expand",
    "Qwen4MoeRope": "rope",
    "Qwen4MoeLinearLayer": "linear_decoder",
    "Qwen4MoeLinearDecodeLayer": "linear_decoder",
    "Qwen4MoeLinearPLELayer": "linear_ple_decoder",
    "Qwen4MoeLinearPLEDecodeLayer": "linear_ple_decoder",
    "Qwen4MoeFullLayer": "full_decoder",
    "Qwen4MoeHead": "head",
}


class Qwen4MoeCraftPipeline(TextCraftPipeline):
    """Declare Qwen4-MoE hybrid linear/full-attention graphs with Hyper-Connections & PLE."""

    @cached_property
    def config(self) -> Qwen4MoeCraftConfig:
        cfg = Qwen4MoeCraftConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen4MoePrecision:
        return Qwen4MoePrecision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            intrinsic_mode=True,
            loop_layout=None,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        built = Qwen4MoeGraph(self.config, sequence_length, self.context_length, self.precision).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(),
            block_names=BLOCK_NAMES,
        )

    def compile(self, **kwargs):
        if self.config.hidden_size < 256:
            raise ValueError("native MoE compilation requires hidden_size >= 256")
        return super().compile(**kwargs)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Qwen4MoeWeightResolver:
        del weight_group
        return Qwen4MoeWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source=f"{self.config.checkpoint_prefix}.embed_tokens.weight",
        )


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
    debug_dir: str | None = None,
):
    pipeline = Qwen4MoeCraftPipeline(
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
    return run_pipeline_debug_cli(Qwen4MoeCraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
