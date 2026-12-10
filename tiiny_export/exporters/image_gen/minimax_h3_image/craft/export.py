"""MiniMax H3 Image native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.common.craft.graph import ComponentGraph

from ..specs import (
    DIT_COMPONENTS,
    MODEL_TYPE,
    MODELS,
    NATIVE_CAPACITY,
    TEXT_CHUNK_TOKENS,
    TEXT_COMPONENTS,
    dit_layer_ranges,
    quantization_options,
    resolve_component_subdir,
    text_layer_ranges,
)
from .dit import DiTConfig
from .graph import (
    build_denoiser,
    build_image_projection,
    build_text_encoder,
    build_vae_decode,
    build_vae_encode,
    build_vision_encoder,
)
from .specs import ALL_CRAFT_COMPONENTS
from .text_encoder import TextConfig
from .vae import VAEConfig
from .vision_encoder import VisionConfig
from .weights import MiniMaxH3ImageWeightResolver


COMPONENTS = ALL_CRAFT_COMPONENTS
_DEFAULT_CFG = MODELS[MODEL_TYPE]
_VISION_PATCH_TOKENS = NATIVE_CAPACITY.vision_patches
_TEXT_TOKEN_LENGTHS = NATIVE_CAPACITY.text
_IMAGE_TOKEN_CAPACITIES = (NATIVE_CAPACITY.projection_tile,)
_DIT_TOKEN_LENGTHS = NATIVE_CAPACITY.dit
_VAE_TILE_SIZE = _DEFAULT_CFG.vae_tile_size
_WEIGHT_GROUP_CHECKPOINT_DIRS: dict[str, tuple[str, ...]] = {
    "vision_encoder": ("text_encoder",),
    **{component: ("text_encoder", "transformer") for component in TEXT_COMPONENTS},
    "image_projection": ("transformer",),
    **{component: ("transformer",) for component in DIT_COMPONENTS},
    "vae_encode": ("vae",),
    "vae_decode": ("vae",),
}


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown MiniMax H3 Image component: {component}")
    use_fa = component not in ("image_projection", "vae_encode", *DIT_COMPONENTS)
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=2 if use_fa else 0,
        llm_opt=False,
    )


class MiniMaxH3ImageCraftPipeline(CraftExportPipeline):
    """Declare MiniMax H3 Image vision, text, projection, denoiser, and VAE Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "minimax_h3_image",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {COMPONENTS}")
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

    def _load_json(self, relpath: str) -> dict[str, Any]:
        path = self.model_dir / relpath
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _load_vision_config(self) -> VisionConfig:
        raw = self._load_json("text_encoder/config.json")
        return VisionConfig.from_dict(raw) if raw else VisionConfig()

    def _load_text_config(self) -> TextConfig:
        te_raw = self._load_json("text_encoder/config.json")
        tr_dir = resolve_component_subdir(self.model_dir, "transformer")
        tr_raw = self._load_json(f"{tr_dir}/config.json")
        return TextConfig.from_dicts(te_raw, tr_raw) if (te_raw or tr_raw) else TextConfig()

    def _load_dit_config(self) -> DiTConfig:
        tr_dir = resolve_component_subdir(self.model_dir, "transformer")
        raw = self._load_json(f"{tr_dir}/config.json")
        return DiTConfig.from_dict(raw) if raw else DiTConfig()

    def _load_vae_config(self) -> VAEConfig:
        vae_dir = resolve_component_subdir(self.model_dir, "vae")
        raw = self._load_json(f"{vae_dir}/config.json")
        return VAEConfig.from_dict(raw) if raw else VAEConfig()

    def _wrap_built_graph(
        self,
        built: ComponentGraph,
        *,
        bucket: str | int,
        graph_name: str,
        options_component: str | None = None,
    ) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=graph_name,
            weight_group=built.component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(options_component or built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vision_encoder_spec(self) -> CraftGraphSpec:
        built = build_vision_encoder(
            self._load_vision_config(),
            patch_sequence_length=_VISION_PATCH_TOKENS,
            window=1024,
            kv_precision="hmfp8",
            **self.weight_options["vision_encoder"],
        )
        return self._wrap_built_graph(
            built,
            bucket="__default__",
            graph_name=format_graph_name(self.model_name, "vision_encoder", f"p{_VISION_PATCH_TOKENS}"),
        )

    def _build_text_encoder_spec(self, seq_len: int, component: str = "text_encoder") -> CraftGraphSpec:
        config = self._load_text_config()
        index = TEXT_COMPONENTS.index(component)
        built = build_text_encoder(
            config,
            sequence_length=seq_len,
            window=TEXT_CHUNK_TOKENS,
            layer_range=text_layer_ranges(config.num_export_layers)[index],
            component=component,
            **self.weight_options["text_encoder"],
        )
        return self._wrap_built_graph(
            built,
            bucket=str(seq_len),
            graph_name=format_graph_name(self.model_name, component, f"t{seq_len}"),
            options_component="text_encoder",
        )

    def _build_image_projection_spec(self, capacity: int) -> CraftGraphSpec:
        built = build_image_projection(
            self._load_dit_config(),
            image_token_capacity=capacity,
            **self.weight_options["image_projection"],
        )
        return self._wrap_built_graph(
            built,
            bucket=str(capacity),
            graph_name=format_graph_name(self.model_name, "image_projection", f"i{capacity}"),
        )

    def _build_denoiser_spec(self, tokens: int, component: str = "denoiser") -> CraftGraphSpec:
        config = self._load_dit_config()
        index = DIT_COMPONENTS.index(component)
        built = build_denoiser(
            config,
            packed_length=tokens,
            layer_range=dit_layer_ranges(config.num_layers)[index],
            component=component,
            **self.weight_options["denoiser"],
        )
        return self._wrap_built_graph(
            built,
            bucket=str(tokens),
            graph_name=format_graph_name(self.model_name, component, f"tok{tokens}"),
            options_component="denoiser",
        )

    def _build_vae_encode_spec(self) -> CraftGraphSpec:
        built = build_vae_encode(
            self._load_vae_config(),
            tile_size=_VAE_TILE_SIZE,
            **self.weight_options["vae_encode"],
        )
        return self._wrap_built_graph(
            built,
            bucket="__default__",
            graph_name=format_graph_name(self.model_name, "vae_encode", f"tile{_VAE_TILE_SIZE}"),
        )

    def _build_vae_decode_spec(self) -> CraftGraphSpec:
        built = build_vae_decode(
            self._load_vae_config(),
            tile_size=_VAE_TILE_SIZE,
            **self.weight_options["vae_decode"],
        )
        return self._wrap_built_graph(
            built,
            bucket="__default__",
            graph_name=format_graph_name(self.model_name, "vae_decode", f"tile{_VAE_TILE_SIZE}"),
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "vision_encoder":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vision_encoder", f"p{_VISION_PATCH_TOKENS}"),
                        self._build_vision_encoder_spec,
                    )
                )
            elif component in TEXT_COMPONENTS:
                for seq_len in _TEXT_TOKEN_LENGTHS:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, f"t{seq_len}"),
                            lambda s=seq_len, c=component: self._build_text_encoder_spec(s, c),
                        )
                    )
            elif component == "image_projection":
                for cap in _IMAGE_TOKEN_CAPACITIES:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "image_projection", f"i{cap}"),
                            lambda c=cap: self._build_image_projection_spec(c),
                        )
                    )
            elif component in DIT_COMPONENTS:
                for tokens in _DIT_TOKEN_LENGTHS:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, f"tok{tokens}"),
                            lambda t=tokens, c=component: self._build_denoiser_spec(t, c),
                        )
                    )
            elif component == "vae_encode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae_encode", f"tile{_VAE_TILE_SIZE}"),
                        self._build_vae_encode_spec,
                    )
                )
            elif component == "vae_decode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae_decode", f"tile{_VAE_TILE_SIZE}"),
                        self._build_vae_decode_spec,
                    )
                )
        return entries

    def cache_namespace(self, weight_group: str) -> str:
        # Independent deployment packages can reuse the same representative compile samples.
        if weight_group in TEXT_COMPONENTS:
            return "text_encoder"
        return "denoiser" if weight_group in DIT_COMPONENTS else weight_group

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> MiniMaxH3ImageWeightResolver:
        return MiniMaxH3ImageWeightResolver.from_component(
            self.model_dir,
            registry,
            checkpoint_dirs=_WEIGHT_GROUP_CHECKPOINT_DIRS[weight_group],
            cache_dir=params_cache_dir,
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = self._load_json("text_encoder/config.json")
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.language_model.embed_tokens.weight",
                shape=(int(text_cfg.get("vocab_size", 151936)), int(text_cfg.get("hidden_size", 5120))),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: MiniMaxH3ImageWeightResolver,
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
    """Build and materialize MiniMax H3 Image's CraftBundle; the pipeline owns publication."""
    pipeline = MiniMaxH3ImageCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


__all__ = [
    "COMPONENTS",
    "MiniMaxH3ImageCraftPipeline",
    "build_options",
    "export_craft_bundle",
]
