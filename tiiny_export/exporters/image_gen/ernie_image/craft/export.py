"""ERNIE Image native Craft pipeline built on CraftExportPipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
    LookupAsset,
    default_llm_build_options,
    format_graph_name,
    materialize_lookup_assets,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph
from tiiny_export.exporters.image_gen.ernie_image.specs import MODELS, parse_size

from .graph import build_text_encoder, build_transformer, build_vae
from .specs import dynamic_image_capacity, max_dynamic_position_size, quantization_options
from .text_encoder import TextConfig
from .transformer import TransformerConfig
from .vae import VAEConfig
from .weights import ErnieImageWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
_MODEL_CONFIG = MODELS["ernie_image_turbo"]
_IMAGE_TOKEN_CAPACITIES = (dynamic_image_capacity(_MODEL_CONFIG),)
_MAX_POSITION_SIZE = max_dynamic_position_size(_MODEL_CONFIG)
_VAE_TILE_SIZES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.vae_tile_sizes)


def build_options(component: str, *, num_text_layers: int = 25) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    if component == "text_encoder":
        return default_llm_build_options(num_layers=num_text_layers, cache_hmfp=False)
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class ErnieImageCraftPipeline(CraftExportPipeline):
    """Declare ERNIE Image text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "ernie_image_turbo",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of ERNIE Image components")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.components = selected
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "weight_options": self.weight_options,
        }

    def _load_text_config(self) -> TextConfig:
        return TextConfig.from_dict(
            json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        )

    def _load_transformer_config(self) -> TransformerConfig:
        return TransformerConfig.from_dict(
            json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        )

    def _load_vae_config(self) -> VAEConfig:
        return VAEConfig.from_dict(
            json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        )

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str, graph_name: str) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=graph_name,
            weight_group=built.component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        config = self._load_text_config()
        context_length = _MODEL_CONFIG.context_length
        input_sequence_length = _MODEL_CONFIG.input_sequence_length
        definition = build_text_encoder(
            config,
            context_length=context_length,
            input_sequence_length=input_sequence_length,
            **self.weight_options["text_encoder"],
        )
        return CraftGraphSpec(
            component="text_encoder",
            bucket="__default__",
            name=format_graph_name(
                self.model_name, "text_encoder", f"ctx{context_length}_seq{input_sequence_length}"
            ),
            weight_group="text_encoder",
            program=definition.program,
            registry=definition.weight_registry,
            compile_options=build_options("text_encoder", num_text_layers=config.active_layers),
        )

    def _build_transformer_spec(self, capacity: int) -> CraftGraphSpec:
        context_length = _MODEL_CONFIG.context_length
        built = build_transformer(
            self._load_transformer_config(),
            image_token_capacity=capacity,
            max_position_size=_MAX_POSITION_SIZE,
            context_length=context_length,
            **self.weight_options["transformer"],
        )
        return self._wrap_built_graph(
            built,
            bucket=f"dynamic_{capacity}",
            graph_name=format_graph_name(self.model_name, "transformer", f"ctx{context_length}_dynamic_{capacity}"),
        )

    def _build_vae_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        built = build_vae(
            self._load_vae_config(),
            tile_size=(tile_h, tile_w),
            **self.weight_options["vae"],
        )
        return self._wrap_built_graph(
            built,
            bucket=f"{tile_w}:{tile_h}",
            graph_name=format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        context_length = _MODEL_CONFIG.context_length
        input_sequence_length = _MODEL_CONFIG.input_sequence_length
        if "text_encoder" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(
                        self.model_name, "text_encoder", f"ctx{context_length}_seq{input_sequence_length}"
                    ),
                    self._build_text_encoder_spec,
                )
            )
        if "transformer" in self.components:
            for cap in _IMAGE_TOKEN_CAPACITIES:
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name, "transformer", f"ctx{context_length}_dynamic_{cap}"
                        ),
                        lambda c=cap: self._build_transformer_spec(c),
                    )
                )
        if "vae" in self.components:
            for tile_h, tile_w in _VAE_TILE_SIZES:
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
                        lambda th=tile_h, tw=tile_w: self._build_vae_spec(th, tw),
                    )
                )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> ErnieImageWeightResolver:
        return ErnieImageWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        config = self._load_text_config()
        return {
            "token_embedding.safetensors": LookupAsset(
                source=config.checkpoint_namespace + "model.embed_tokens.weight",
                shape=(config.vocab_size, config.hidden_size),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: ErnieImageWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "text_encoder":
            return {}
        return {"text_encoder": materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
):
    """Build and materialize ERNIE Image's CraftBundle; the pipeline owns publication."""
    pipeline = ErnieImageCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
