"""Z-Image-Turbo native Craft pipeline built on CraftExportPipeline."""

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
    format_graph_name,
    materialize_lookup_assets,
)
from tiiny_export.exporters.image_gen.z_image_turbo.specs import MODELS, max_latent_extent, parse_size

from .graph import ComponentGraph, build_text_encoder, build_transformer, build_vae
from .specs import dynamic_image_capacity, quantization_options
from .text_encoder import TextConfig
from .transformer import TransformerConfig
from .vae import VAEConfig
from .weights import ZImageWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
_MODEL_CONFIG = MODELS["z_image_turbo"]
_CONTEXT_LENGTH = _MODEL_CONFIG.context_length
_IMAGE_TOKEN_CAPACITIES = (dynamic_image_capacity(_MODEL_CONFIG),)
_MAX_LATENT_H, _MAX_LATENT_W = max_latent_extent(_MODEL_CONFIG)
_ROPE_EXTENT = (max(96, _MAX_LATENT_H), max(96, _MAX_LATENT_W))
_VAE_TILE_WIDTH, _VAE_TILE_HEIGHT = parse_size(_MODEL_CONFIG.vae_tile_sizes[0])
_VAE_TILE_SIZE = (_VAE_TILE_HEIGHT, _VAE_TILE_WIDTH)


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
        flash_attention=2 if component != "vae" else 0,
        llm_opt=False,
    )


class ZImageTurboCraftPipeline(CraftExportPipeline):
    """Declare Z-Image-Turbo text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "z_image_turbo",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
        apply_fp16_weight_scaling: bool = False,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of text_encoder, transformer, vae")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.components = selected
        self.weight_options = resolved_weights
        self.apply_fp16_weight_scaling = bool(apply_fp16_weight_scaling)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "weight_options": self.weight_options,
            "apply_fp16_weight_scaling": self.apply_fp16_weight_scaling,
        }

    def _load_text_config(self) -> TextConfig:
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        return TextConfig.from_dict(raw)

    def _load_transformer_config(self) -> TransformerConfig:
        raw = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        return TransformerConfig.from_dict(raw)

    def _load_vae_config(self) -> VAEConfig:
        raw = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        return VAEConfig.from_dict(raw)

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str, slug: str) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.component, slug),
            weight_group=built.component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "text_encoder" in self.components:
            slug = f"ctx{_CONTEXT_LENGTH}"
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "text_encoder", slug),
                    lambda s=slug: self._wrap_built_graph(
                        build_text_encoder(
                            self._load_text_config(),
                            context_length=_CONTEXT_LENGTH,
                            **self.weight_options["text_encoder"],
                        ),
                        bucket="__default__",
                        slug=s,
                    ),
                )
            )
        if "transformer" in self.components:
            for cap in _IMAGE_TOKEN_CAPACITIES:
                slug = f"ctx{_CONTEXT_LENGTH}_dynamic_{cap}"
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "transformer", slug),
                        lambda c=cap, s=slug: self._wrap_built_graph(
                            build_transformer(
                                self._load_transformer_config(),
                                image_token_capacity=c,
                                context_length=_CONTEXT_LENGTH,
                                rope_extent=_ROPE_EXTENT,
                                apply_fp16_weight_scaling=self.apply_fp16_weight_scaling,
                                **self.weight_options["transformer"],
                            ),
                            bucket=f"dynamic_{c}",
                            slug=s,
                        ),
                    )
                )
        if "vae" in self.components:
            slug = f"{_VAE_TILE_WIDTH}x{_VAE_TILE_HEIGHT}"
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "vae", slug),
                    lambda s=slug: self._wrap_built_graph(
                        build_vae(
                            self._load_vae_config(),
                            tile_size=_VAE_TILE_SIZE,
                            **self.weight_options["vae"],
                        ),
                        bucket=f"{_VAE_TILE_WIDTH}:{_VAE_TILE_HEIGHT}",
                        slug=s,
                    ),
                )
            )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> ZImageWeightResolver:
        return ZImageWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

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
        resolver: ZImageWeightResolver,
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
    """Build and materialize Z-Image-Turbo's CraftBundle; the pipeline owns publication."""
    pipeline = ZImageTurboCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
