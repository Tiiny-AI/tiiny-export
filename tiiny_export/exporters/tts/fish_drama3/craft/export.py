"""Standalone Craft pipelines for the Drama 3 backbone, Codebook-MTP and streaming codec."""

from __future__ import annotations

from functools import cached_property, partial
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    GraphEntry,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    format_graph_name,
    materialize_lookup_assets,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from ..specs import (
    CODEBOOK_EMBEDDING,
    CODEC_CHUNK_SIZE,
    CODEC_ENCODER_CHUNK_SIZE,
    INPUT_SEQUENCE_LENGTHS,
    TOKEN_EMBEDDING,
)
from .graph import CodebookMTPGraph, Drama3Graph, Drama3Precision, build_codec_decoder_spec, build_codec_encoder_spec
from .model import Drama3Config
from .specs import CodebookMTPConfig
from .weights import Drama3CodecWeightResolver, Drama3WeightResolver


BLOCK_NAMES = {
    "Drama3Rope": "rope",
    "Drama3LinearLayer": "linear_decoder",
    "Drama3LinearDecodeLayer": "linear_decoder",
    "Drama3FullLayer": "full_decoder",
    "Drama3Head": "head",
}


class Drama3Pipeline(TextCraftPipeline):
    """Declare Drama 3 backbone prefill, decode and token embedding lookup."""

    @cached_property
    def config(self) -> Drama3Config:
        cfg = Drama3Config.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> Drama3Precision:
        return Drama3Precision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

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
        built = Drama3Graph(self.config, sequence_length, self.context_length, self.precision).build()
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
    ) -> Drama3WeightResolver:
        del weight_group
        return Drama3WeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="model.language_model.embed_tokens.weight",
            filename=TOKEN_EMBEDDING,
        )


class CodebookMTPPipeline(CraftExportPipeline):
    """Nine sequential codebook predictions, with a shared parameter pool for both sequence lengths."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.context_length = context_length
        self.int8 = int8
        self.quant_groups = quant_groups
        self.cache_hmfp = cache_hmfp

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "context_length": self.context_length,
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }

    @cached_property
    def config(self) -> CodebookMTPConfig:
        return CodebookMTPConfig.from_model_dir(self.model_dir)

    @cached_property
    def precision(self) -> Drama3Precision:
        return Drama3Precision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    def graph_entries(self) -> list[GraphEntry]:
        entries = []
        for codebook in range(1, self.config.num_codebooks):
            component = f"mtp_{codebook}"
            for length in INPUT_SEQUENCE_LENGTHS:
                name = format_graph_name(self.model_name, component, f"ctx{self.context_length}_s{length}")
                graph = CodebookMTPGraph(self.config, codebook, length, self.context_length, self.precision)
                entries.append(GraphEntry(name, partial(self._build_spec, name, component, graph)))
        return entries

    def _build_spec(self, name: str, component: str, graph: CodebookMTPGraph) -> CraftGraphSpec:
        built = graph.build()
        return CraftGraphSpec(
            component=component,
            bucket=graph.sequence_length,
            name=name,
            weight_group="mtp",
            program=built.program,
            registry=built.registry,
            compile_options=default_llm_build_options(
                num_layers=graph.num_layers,
                cache_hmfp=self.cache_hmfp,
                opt_level=2,
                subgraph_level=0,
                intrinsic_mode=True,
                loop_layout=None,
            ),
            block_names={
                "Drama3Rope": "rope",
                "MTPFirstSharedLayer": "mtp_first_shared",
                "MTPLayer": "mtp_layer",
                "MTPHead": "mtp_head",
            },
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        # Shared by the backbone input (c1) and the first tower layer (c2..c9).
        return token_embedding_asset(
            vocab_size=self.config.num_codebooks * self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="audio_decoder.codebook_embeddings.weight",
            filename=CODEBOOK_EMBEDDING,
        )

    def materialize_assets(
        self, weight_group: str, resolver: CraftWeightResolver, bundle_root: Path
    ) -> dict[str, dict[str, str]]:
        del weight_group
        return {"mtp_1": materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)}


class Drama3CodecPipeline(CraftExportPipeline):
    """Independent PCM encoder and decoder graphs sharing the projected RVQ tables."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        codec_path: str | Path | None = None,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.codec_path = str(Path(codec_path).resolve()) if codec_path is not None else None
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "codec_path": self.codec_path,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
        }

    def create_resolver(
        self, weight_group: str, registry: BindingRegistry, params_cache_dir: Path
    ) -> Drama3CodecWeightResolver:
        del weight_group
        return Drama3CodecWeightResolver(
            self.model_dir, registry, codec_path=self.codec_path, cache_dir=params_cache_dir
        )

    def graph_entries(self) -> list[GraphEntry]:
        builders = {
            "codec_encoder": (CODEC_ENCODER_CHUNK_SIZE, build_codec_encoder_spec),
            "codec_decoder": (CODEC_CHUNK_SIZE, build_codec_decoder_spec),
        }
        precision = resolve_component_quantization(
            components=tuple(builders),
            attention_components=tuple(builders),
            default_weight_bits=8,
            default_act_bits=8,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        entries = []
        for component, (chunk_size, build) in builders.items():
            name = format_graph_name(self.model_name, component, str(chunk_size))
            q = precision[component]
            entries.append(
                GraphEntry(
                    name,
                    partial(
                        build,
                        graph_name=name,
                        chunk_size=chunk_size,
                        attention_bits=q["attention_bits"],
                        ffn_bits=q["ffn_bits"],
                        head_bits=q["head_bits"],
                        act_bits=q["act_bits"],
                    ),
                )
            )
        return entries


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int,
    input_sequence_lengths: tuple[int, ...] = INPUT_SEQUENCE_LENGTHS,
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize a shared-weight CraftBundle for the Drama 3 backbone."""
    pipeline = Drama3Pipeline(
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


def export_mtp_bundle(*, output_dir: str, cache_dir: str, debug_dir: str | None = None, **kwargs):
    pipeline = CodebookMTPPipeline(**kwargs)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def export_codec_bundle(
    *, output_dir: str, cache_dir: str, codec_checkpoint: tuple[int, int] | None, debug_dir: str | None = None, **kwargs
):
    del codec_checkpoint  # Included in the group fingerprint only.
    pipeline = Drama3CodecPipeline(**kwargs)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None):
    return run_pipeline_debug_cli(Drama3Pipeline, argv=argv)


if __name__ == "__main__":
    main()
