"""Krea 2 native Craft pipeline built on CraftExportPipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import (
    ComponentGraph,
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
    LookupAsset,
    format_graph_name,
    materialize_lookup_assets,
)
from tiiny_export.exporters.image_gen.krea2.specs import (
    MODELS,
    dynamic_image_capacity,
    max_latent_extent,
    parse_size,
)

from .graph import build_text_encoder, build_transformer, build_vae
from .specs import quantization_options
from .text_encoder import TextConfig
from .transformer import TransformerConfig
from .vae import VAEConfig
from .weights import Krea2WeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
_MODEL_CONFIG = MODELS["krea2_turbo"]
_CONTEXT_LENGTH = _MODEL_CONFIG.context_length
_SELECT_LAYERS = _MODEL_CONFIG.text_encoder_select_layers
_IMAGE_CAPACITY = dynamic_image_capacity(_MODEL_CONFIG)
_ROPE_EXTENT = max_latent_extent(_MODEL_CONFIG)
_VAE_TILE_SIZES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.vae_tile_sizes)


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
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


class Krea2CraftPipeline(CraftExportPipeline):
    """Declare Krea 2 text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "krea2_turbo",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of Krea 2 components")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("require 4/8-bit weights")
        self.components = selected
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "weight_options": self.weight_options,
        }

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

    def _load_text_config(self) -> TextConfig:
        raw = json.loads((self.model_dir / "text_encoder/config.json").read_text(encoding="utf-8"))
        return TextConfig.from_dict(raw)

    def _load_transformer_config(self) -> TransformerConfig:
        raw = json.loads((self.model_dir / "transformer/config.json").read_text(encoding="utf-8"))
        return TransformerConfig.from_dict(raw)

    def _load_vae_config(self) -> VAEConfig:
        raw = json.loads((self.model_dir / "vae/config.json").read_text(encoding="utf-8"))
        return VAEConfig.from_dict(raw)

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "text_encoder" in self.components:
            graph_name = format_graph_name(self.model_name, "text_encoder", f"ctx{_CONTEXT_LENGTH}")
            entries.append(
                GraphEntry(
                    graph_name,
                    lambda name=graph_name: self._wrap_built_graph(
                        build_text_encoder(
                            self._load_text_config(),
                            context_length=_CONTEXT_LENGTH,
                            select_layers=_SELECT_LAYERS,
                            **self.weight_options["text_encoder"],
                        ),
                        bucket="__default__",
                        graph_name=name,
                    ),
                )
            )
        if "transformer" in self.components:
            graph_name = format_graph_name(
                self.model_name, "transformer", f"ctx{_CONTEXT_LENGTH}_dynamic_{_IMAGE_CAPACITY}"
            )
            entries.append(
                GraphEntry(
                    graph_name,
                    lambda name=graph_name: self._wrap_built_graph(
                        build_transformer(
                            self._load_transformer_config(),
                            image_token_capacity=_IMAGE_CAPACITY,
                            context_length=_CONTEXT_LENGTH,
                            rope_extent=_ROPE_EXTENT,
                            **self.weight_options["transformer"],
                        ),
                        bucket=f"dynamic_{_IMAGE_CAPACITY}",
                        graph_name=name,
                    ),
                )
            )
        if "vae" in self.components:
            for tile_h, tile_w in _VAE_TILE_SIZES:
                graph_name = format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}")
                entries.append(
                    GraphEntry(
                        graph_name,
                        lambda th=tile_h, tw=tile_w, name=graph_name: self._wrap_built_graph(
                            build_vae(
                                self._load_vae_config(),
                                tile_size=(th, tw),
                                **self.weight_options["vae"],
                            ),
                            bucket=f"{tw}:{th}",
                            graph_name=name,
                        ),
                    )
                )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Krea2WeightResolver:
        return Krea2WeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        config = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = config.get("text_config", config)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: Krea2WeightResolver,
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
    """Build and materialize Krea 2's CraftBundle; the pipeline owns publication."""
    pipeline = Krea2CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
