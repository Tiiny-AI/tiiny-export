"""Flux.2 native Craft pipeline built on CraftExportPipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
    LookupAsset,
    format_graph_name,
    materialize_lookup_assets,
)

from .graph import (
    ComponentGraph,
    build_text_encoder,
    build_transformer,
    build_vae_decoder,
    build_vae_encoder,
)
from .specs import quantization_options
from .text_encoder import TextConfig
from .transformer import TransformerConfig
from .vae import VAEConfig
from .weights import FluxWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae", "vae_encoder")
TOKEN_BUCKETS = (11776,)
VAE_TILE_SIZES = ((512, 512), (768, 768))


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
        flash_attention=0 if component in ("vae", "vae_encoder") else 2,
        llm_opt=False,
    )


class FluxCraftPipeline(CraftExportPipeline):
    """Declare Flux.2 text_encoder, transformer, vae, and vae_encoder Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "flux.2_klein_4b",
        components: tuple[str, ...] = COMPONENTS,
        context_length: int = 512,
        token_buckets: tuple[int, ...] = TOKEN_BUCKETS,
        rope_extent: tuple[int, int] = (96, 96),
        vae_decoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        vae_encoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        output_layers: tuple[int, int, int] = (9, 18, 27),
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        buckets = tuple(int(t) for t in token_buckets)
        dec_tiles = tuple((int(h), int(w)) for h, w in vae_decoder_tile_sizes)
        enc_tiles = tuple((int(h), int(w)) for h, w in vae_encoder_tile_sizes)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of Flux.2 components")
        if not buckets or len(set(buckets)) != len(buckets):
            raise ValueError("token_buckets must be nonempty and unique")
        if not dec_tiles or len(set(dec_tiles)) != len(dec_tiles):
            raise ValueError("vae_decoder_tile_sizes must be nonempty and unique")
        if not enc_tiles or len(set(enc_tiles)) != len(enc_tiles):
            raise ValueError("vae_encoder_tile_sizes must be nonempty and unique")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.components = selected
        self.context_length = int(context_length)
        self.token_buckets = buckets
        self.rope_extent = (int(rope_extent[0]), int(rope_extent[1]))
        self.vae_decoder_tile_sizes = dec_tiles
        self.vae_encoder_tile_sizes = enc_tiles
        self.output_layers = (int(output_layers[0]), int(output_layers[1]), int(output_layers[2]))
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "context_length": self.context_length,
            "token_buckets": list(self.token_buckets),
            "rope_extent": list(self.rope_extent),
            "vae_decoder_tile_sizes": [list(size) for size in self.vae_decoder_tile_sizes],
            "vae_encoder_tile_sizes": [list(size) for size in self.vae_encoder_tile_sizes],
            "output_layers": list(self.output_layers),
            "weight_options": self.weight_options,
        }

    def _load_text_config(self) -> TextConfig:
        return TextConfig.from_dict(json.loads((self.model_dir / "text_encoder" / "config.json").read_text("utf-8")))

    def _load_transformer_config(self) -> TransformerConfig:
        return TransformerConfig.from_dict(
            json.loads((self.model_dir / "transformer" / "config.json").read_text("utf-8"))
        )

    def _load_vae_config(self) -> VAEConfig:
        return VAEConfig.from_dict(json.loads((self.model_dir / "vae" / "config.json").read_text("utf-8")))

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str | int, name: str) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=name,
            weight_group=built.component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_encoder":
                name = format_graph_name(self.model_name, "text_encoder", f"ctx{self.context_length}")
                entries.append(
                    GraphEntry(
                        name,
                        lambda graph_name=name: self._wrap_built_graph(
                            build_text_encoder(
                                self._load_text_config(),
                                context_length=self.context_length,
                                output_layers=self.output_layers,
                                **self.weight_options["text_encoder"],
                            ),
                            bucket="__default__",
                            name=graph_name,
                        ),
                    )
                )
            elif component == "transformer":
                for capacity in self.token_buckets:
                    name = format_graph_name(
                        self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{capacity}"
                    )
                    entries.append(
                        GraphEntry(
                            name,
                            lambda c=capacity, graph_name=name: self._wrap_built_graph(
                                build_transformer(
                                    self._load_transformer_config(),
                                    image_token_capacity=c,
                                    context_length=self.context_length,
                                    rope_extent=self.rope_extent,
                                    **self.weight_options["transformer"],
                                ),
                                bucket=c,
                                name=graph_name,
                            ),
                        )
                    )
            elif component == "vae":
                for tile_h, tile_w in self.vae_decoder_tile_sizes:
                    name = format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}")
                    entries.append(
                        GraphEntry(
                            name,
                            lambda th=tile_h, tw=tile_w, graph_name=name: self._wrap_built_graph(
                                build_vae_decoder(
                                    self._load_vae_config(),
                                    tile_size=(th, tw),
                                    **self.weight_options["vae"],
                                ),
                                bucket=f"{tw}:{th}",
                                name=graph_name,
                            ),
                        )
                    )
            elif component == "vae_encoder":
                for tile_h, tile_w in self.vae_encoder_tile_sizes:
                    name = format_graph_name(self.model_name, "vae_encoder", f"{tile_w}x{tile_h}")
                    entries.append(
                        GraphEntry(
                            name,
                            lambda th=tile_h, tw=tile_w, graph_name=name: self._wrap_built_graph(
                                build_vae_encoder(
                                    self._load_vae_config(),
                                    tile_size=(th, tw),
                                    **self.weight_options["vae_encoder"],
                                ),
                                bucket=f"{tw}:{th}",
                                name=graph_name,
                            ),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> FluxWeightResolver:
        return FluxWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        config = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.embed_tokens.weight",
                shape=(int(config["vocab_size"]), int(config["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: FluxWeightResolver,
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
) -> CraftBundle:
    """Build and materialize Flux.2's CraftBundle; the pipeline owns publication."""
    pipeline = FluxCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
