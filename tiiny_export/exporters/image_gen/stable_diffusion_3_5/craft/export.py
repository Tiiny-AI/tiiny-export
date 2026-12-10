"""Export and compile SD3.5 Craft graphs (CLIP-L, CLIP-G, T5-XXL, MMDiT, VAE)."""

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

from .clip import CLIPConfig
from .graph import ComponentGraph, build_clip, build_t5, build_transformer, build_vae
from .specs import quantization_options
from .t5 import T5Config
from .transformer import TransformerConfig
from .vae import VAEConfig
from .weights import SD35WeightResolver


COMPONENTS = ("clip_l", "clip_g", "t5", "transformer", "vae")
IMAGE_TOKEN_CAPACITIES = (6144,)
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
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class SD35CraftPipeline(CraftExportPipeline):
    """Declare SD3.5 clip_l, clip_g, t5, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "stable_diffusion_3_5_large_turbo",
        components: tuple[str, ...] = COMPONENTS,
        clip_sequence_length: int = 77,
        t5_sequence_length: int = 256,
        image_token_capacities: tuple[int, ...] = IMAGE_TOKEN_CAPACITIES,
        vae_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        caps = tuple(int(c) for c in image_token_capacities)
        tiles = tuple((int(h), int(w)) for h, w in vae_tile_sizes)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of SD3.5 components")
        if not caps or len(set(caps)) != len(caps) or any(c <= 0 or c % 64 for c in caps):
            raise ValueError("image_token_capacities must be nonempty, unique positive multiples of 64")
        if not tiles or len(set(tiles)) != len(tiles):
            raise ValueError("vae_tile_sizes must be nonempty and unique")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.components = selected
        self.clip_sequence_length = int(clip_sequence_length)
        self.t5_sequence_length = int(t5_sequence_length)
        self.image_token_capacities = caps
        self.vae_tile_sizes = tiles
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "clip_sequence_length": self.clip_sequence_length,
            "t5_sequence_length": self.t5_sequence_length,
            "image_token_capacities": list(self.image_token_capacities),
            "vae_tile_sizes": [list(size) for size in self.vae_tile_sizes],
            "weight_options": self.weight_options,
        }

    def _load_clip_config(self, component: str) -> CLIPConfig:
        subfolder = "text_encoder" if component == "clip_l" else "text_encoder_2"
        return CLIPConfig.from_dict(json.loads((self.model_dir / subfolder / "config.json").read_text("utf-8")))

    def _load_t5_config(self) -> T5Config:
        return T5Config.from_dict(json.loads((self.model_dir / "text_encoder_3" / "config.json").read_text("utf-8")))

    def _load_transformer_config(self) -> TransformerConfig:
        return TransformerConfig.from_dict(
            json.loads((self.model_dir / "transformer" / "config.json").read_text("utf-8"))
        )

    def _load_vae_config(self) -> VAEConfig:
        return VAEConfig.from_dict(json.loads((self.model_dir / "vae" / "config.json").read_text("utf-8")))

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str | int) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.name),
            weight_group=built.component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        text_len = self.clip_sequence_length + self.t5_sequence_length
        entries: list[GraphEntry] = []
        for component in self.components:
            if component in ("clip_l", "clip_g"):
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"{component}_seq{self.clip_sequence_length}"),
                        lambda comp=component: self._wrap_built_graph(
                            build_clip(
                                self._load_clip_config(comp),
                                component=comp,
                                sequence_length=self.clip_sequence_length,
                                **self.weight_options[comp],
                            ),
                            bucket="__default__",
                        ),
                    )
                )
            elif component == "t5":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"t5_seq{self.t5_sequence_length}"),
                        lambda: self._wrap_built_graph(
                            build_t5(
                                self._load_t5_config(),
                                sequence_length=self.t5_sequence_length,
                                **self.weight_options["t5"],
                            ),
                            bucket="__default__",
                        ),
                    )
                )
            elif component == "transformer":
                for capacity in self.image_token_capacities:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"transformer_dynamic_{capacity}_text{text_len}"),
                            lambda c=capacity: self._wrap_built_graph(
                                build_transformer(
                                    self._load_transformer_config(),
                                    image_token_capacity=c,
                                    text_sequence_length=text_len,
                                    **self.weight_options["transformer"],
                                ),
                                bucket=f"dynamic_{c}",
                            ),
                        )
                    )
            elif component == "vae":
                for height, width in self.vae_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"vae_{width}x{height}"),
                            lambda h=height, w=width: self._wrap_built_graph(
                                build_vae(
                                    self._load_vae_config(),
                                    tile_size=(h, w),
                                    **self.weight_options["vae"],
                                ),
                                bucket=f"{w}:{h}",
                            ),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> SD35WeightResolver:
        return SD35WeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        assets: dict[str, LookupAsset] = {}
        for component, filename in (
            ("clip_l", "clip_l_token_embedding.safetensors"),
            ("clip_g", "clip_g_token_embedding.safetensors"),
        ):
            if component in self.components:
                cfg = self._load_clip_config(component)
                assets[filename] = LookupAsset(
                    "text_model.embeddings.token_embedding.weight", (cfg.vocab_size, cfg.hidden_size)
                )
        if "t5" in self.components:
            cfg = self._load_t5_config()
            assets["t5_token_embedding.safetensors"] = LookupAsset("shared.weight", (cfg.vocab_size, cfg.d_model))
        if "transformer" in self.components:
            cfg = self._load_transformer_config()
            assets["transformer_position_embedding.safetensors"] = LookupAsset(
                "pos_embed.pos_embed", (1, cfg.pos_embed_max_size * cfg.pos_embed_max_size, cfg.hidden_size)
            )
        return assets

    def materialize_assets(
        self,
        weight_group: str,
        resolver: SD35WeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        asset_map = {
            "clip_l": "clip_l_token_embedding.safetensors",
            "clip_g": "clip_g_token_embedding.safetensors",
            "t5": "t5_token_embedding.safetensors",
            "transformer": "transformer_position_embedding.safetensors",
        }
        target_name = asset_map.get(weight_group)
        if target_name is None:
            return {}
        decl = self.lookup_assets().get(target_name)
        if decl is None:
            return {}
        return {weight_group: materialize_lookup_assets(resolver, {target_name: decl}, bundle_root)}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
) -> CraftBundle:
    """Build and materialize SD3.5's CraftBundle; the pipeline owns publication."""
    pipeline = SD35CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
