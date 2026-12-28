"""Qwen3.5 native Craft pipeline built on TextCraftPipeline (with optional MTP graphs)."""

from __future__ import annotations

from collections.abc import Sequence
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
    format_graph_name,
    run_pipeline_debug_cli,
    token_embedding_asset,
)
from tiiny_export.exporters.common.craft.qwen_vision import export_vision_craft_bundle  # noqa: F401

from .graph import Qwen35GDNCommitGraph, Qwen35Graph, Qwen35MTPGraph, Qwen35Precision
from .model import Qwen35CraftConfig
from .weights import Qwen35WeightResolver


BLOCK_NAMES = {
    "Qwen35Rope": "rope",
    "Qwen35LinearLayer": "linear_decoder",
    "Qwen35LinearDecodeLayer": "linear_decoder",
    "Qwen35LinearVerifyLayer": "linear_verify_decoder",
    "Qwen35FullLayer": "full_decoder",
    "Qwen35Head": "head",
    "Qwen35MTPPrefillHead": "head",
    "Qwen35MTPFullHead": "head",
    "Qwen35MTPFusion": "mtp_fusion",
    "Qwen35MTPDecodeHead": "mtp_head",
    "Qwen35MTPNormHead": "mtp_norm_head",
    "Qwen35GDNPack": "gdn_pack",
    "Qwen35GDNUnpack": "gdn_unpack",
    "Qwen35GDNCommitLayer": "gdn_commit_layer",
}


class Qwen35CraftPipeline(TextCraftPipeline):
    """Declare Qwen3.5 hybrid linear/full-attention graphs, optional MTP graphs, and embedding lookup."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int,
        input_sequence_lengths: Sequence[int] = (256, 1),
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
        mtp_num_draft_tokens: int = 0,
        mtp_sequence_lengths: Sequence[int] = (),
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
        self.mtp_num_draft_tokens = int(mtp_num_draft_tokens)
        self.mtp_sequence_lengths = tuple(int(length) for length in mtp_sequence_lengths)
        if self.mtp_num_draft_tokens > 0 and (
            not self.mtp_sequence_lengths or len(set(self.mtp_sequence_lengths)) != len(self.mtp_sequence_lengths)
        ):
            raise ValueError("MTP requires nonempty distinct mtp_sequence_lengths")

    @property
    def mtp_enabled(self) -> bool:
        return self.mtp_num_draft_tokens > 0

    def worker_kwargs(self) -> dict[str, Any]:
        kwargs = super().worker_kwargs()
        if self.mtp_enabled:
            kwargs["mtp_num_draft_tokens"] = self.mtp_num_draft_tokens
            kwargs["mtp_sequence_lengths"] = list(self.mtp_sequence_lengths)
        return kwargs

    @cached_property
    def config(self) -> Qwen35CraftConfig:
        cfg = Qwen35CraftConfig.from_model_dir(self.model_dir)
        cfg.validate(
            context_length=self.context_length,
            sequence_lengths=self.input_sequence_lengths,
            mtp_num_draft_tokens=self.mtp_num_draft_tokens,
            mtp_sequence_lengths=self.mtp_sequence_lengths,
            model_dir=self.model_dir if self.mtp_enabled else None,
        )
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Qwen35Precision:
        return Qwen35Precision.from_quant(
            int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp
        )

    def compile_options(self, *, num_layers: int | None = None) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers if num_layers is None else num_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            intrinsic_mode=True,
            loop_layout=None,
        )

    def mtp_graph_name(self, sequence_length: int) -> str:
        return format_graph_name(
            self.model_name,
            "mtp",
            f"ctx{self.context_length}_s{sequence_length}",
        )

    def gdn_commit_graph_name(self, sequence_length: int) -> str:
        return format_graph_name(
            self.model_name,
            "gdn_commit",
            f"ctx{self.context_length}_s{sequence_length}",
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        built = Qwen35Graph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            return_hidden=self.mtp_enabled,
        ).build()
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

    def build_mtp_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        include_lm_head = sequence_length == 1
        built = Qwen35MTPGraph(
            self.config,
            sequence_length,
            self.context_length,
            self.precision,
            include_lm_head=include_lm_head,
        ).build()
        return CraftGraphSpec(
            component="mtp",
            bucket=sequence_length,
            name=self.mtp_graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(num_layers=1),
            block_names=BLOCK_NAMES,
        )

    def build_gdn_commit_graph(self, sequence_length: int) -> CraftGraphSpec:
        graph = Qwen35GDNCommitGraph(self.config, sequence_length)
        built = graph.build()
        return CraftGraphSpec(
            component="gdn_commit",
            bucket=sequence_length,
            name=self.gdn_commit_graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(num_layers=len(graph.linear_indices)),
            block_names=BLOCK_NAMES,
        )

    def build_graphs(self) -> list[CraftGraphSpec]:
        specs = super().build_graphs()
        if self.mtp_enabled:
            for length in self.mtp_sequence_lengths:
                specs.append(self.build_mtp_graph_for_length(length))
            specs.append(self.build_gdn_commit_graph(self.mtp_num_draft_tokens + 1))
        return specs

    def build_graph(self, graph_name: str) -> CraftGraphSpec | None:
        if self.mtp_enabled:
            for length in self.mtp_sequence_lengths:
                if self.mtp_graph_name(length) == graph_name:
                    return self.build_mtp_graph_for_length(length)
            verify_length = self.mtp_num_draft_tokens + 1
            if self.gdn_commit_graph_name(verify_length) == graph_name:
                return self.build_gdn_commit_graph(verify_length)
        return super().build_graph(graph_name)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Qwen35WeightResolver:
        del weight_group
        return Qwen35WeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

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
    context_length: int,
    input_sequence_lengths: tuple[int, ...] = (256, 1),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    mtp_num_draft_tokens: int = 0,
    mtp_sequence_lengths: tuple[int, ...] = (),
    debug_dir: str | None = None,
):
    """Build and materialize Qwen3.5's CraftBundle; the main pipeline owns publication."""
    pipeline = Qwen35CraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
        mtp_num_draft_tokens=mtp_num_draft_tokens,
        mtp_sequence_lengths=mtp_sequence_lengths,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(Qwen35CraftPipeline, argv=argv)


if __name__ == "__main__":
    main()
