"""FLUX 3 Image Klein native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.common.craft.graph import ComponentGraph

from ..specs import MODEL_TYPE, MODELS, capacity_config, parse_size
from .graph import (
    build_joint,
    build_output,
    build_stream,
    build_text_encoder,
    build_vae_decoder,
    build_vae_encoder,
)
from .specs import ALL_CRAFT_COMPONENTS, TRANSFORMER_COMPONENTS, quantization_options
from .text_encoder import TextConfig
from .transformer import StreamMode, TransformerConfig
from .vae import VAEConfig
from .weights import Flux3WeightResolver


COMPONENTS = ALL_CRAFT_COMPONENTS
_MODEL_CONFIG = capacity_config(MODELS[MODEL_TYPE])
_VAE_DECODER_TILES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.decoder_sizes)
_VAE_ENCODER_TILES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.encoder_sizes)
_STREAM_MODES: dict[str, tuple[StreamMode, tuple[int, ...]]] = {
    "transformer_image_stream": ("image", _MODEL_CONFIG.image_stream_tokens),
    "transformer_reference_stream": ("reference", _MODEL_CONFIG.reference_stream_tokens),
    "transformer_text_stream": ("text", _MODEL_CONFIG.text_stream_tokens),
}


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown FLUX 3 component: {component}")
    use_fa = component not in ("vae_decoder", "vae_encoder", "transformer_output")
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


class Flux3CraftPipeline(CraftExportPipeline):
    """Declare FLUX 3 text encoder, 5-stage split DiT, and VAE decoder/encoder Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "flux.3_image_klein",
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

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str | int, bucket_slug: str) -> CraftGraphSpec:
        weight_group = "transformer" if built.component.startswith("transformer_") else built.component
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.component, bucket_slug),
            weight_group=weight_group,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _load_root_config(self) -> dict[str, Any]:
        root_cfg = self.model_dir / "config.json"
        if root_cfg.is_file():
            return json.loads(root_cfg.read_text(encoding="utf-8"))
        return {}

    def _load_text_config(self) -> TextConfig:
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        return TextConfig.from_dict(raw)

    def _load_transformer_config(self) -> TransformerConfig:
        root = self._load_root_config()
        if "dit" in root:
            return TransformerConfig.from_dict(root)
        tr_cfg = self.model_dir / "transformer" / "config.json"
        if tr_cfg.is_file():
            return TransformerConfig.from_dict(json.loads(tr_cfg.read_text(encoding="utf-8")))
        return TransformerConfig()

    def _load_vae_config(self) -> VAEConfig:
        vae_cfg = self.model_dir / "vae" / "config.json"
        if vae_cfg.is_file():
            return VAEConfig.from_dict(json.loads(vae_cfg.read_text(encoding="utf-8")))
        return VAEConfig()

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        text_tokens = _MODEL_CONFIG.text_tokens
        residual_scale = _MODEL_CONFIG.residual_scale
        for component in self.components:
            if component == "text_encoder":
                slug = f"s{text_tokens}"
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "text_encoder", slug),
                        lambda s=slug: self._wrap_built_graph(
                            build_text_encoder(
                                self._load_text_config(),
                                sequence_length=text_tokens,
                                residual_scale=residual_scale,
                                **self.weight_options["text_encoder"],
                            ),
                            bucket="__default__",
                            bucket_slug=s,
                        ),
                    )
                )
            elif component in _STREAM_MODES:
                mode, buckets = _STREAM_MODES[component]
                for tokens in buckets:
                    slug = f"t{tokens}"
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, slug),
                            lambda comp=component, m=mode, tok=tokens, s=slug: self._wrap_built_graph(
                                build_stream(
                                    self._load_transformer_config(),
                                    mode=m,
                                    tokens=tok,
                                    residual_scale=residual_scale,
                                    **self.weight_options[comp],
                                ),
                                bucket=tok,
                                bucket_slug=s,
                            ),
                        )
                    )
            elif component == "transformer_joint":
                for tokens in _MODEL_CONFIG.joint_tokens:
                    slug = f"t{tokens}"
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "transformer_joint", slug),
                            lambda tok=tokens, s=slug: self._wrap_built_graph(
                                build_joint(
                                    self._load_transformer_config(),
                                    tokens=tok,
                                    residual_scale=residual_scale,
                                    **self.weight_options["transformer_joint"],
                                ),
                                bucket=tok,
                                bucket_slug=s,
                            ),
                        )
                    )
            elif component == "transformer_output":
                for tokens in _MODEL_CONFIG.output_tokens:
                    slug = f"t{tokens}"
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "transformer_output", slug),
                            lambda tok=tokens, s=slug: self._wrap_built_graph(
                                build_output(
                                    self._load_transformer_config(),
                                    tokens=tok,
                                    residual_scale=residual_scale,
                                    **self.weight_options["transformer_output"],
                                ),
                                bucket=tok,
                                bucket_slug=s,
                            ),
                        )
                    )
            elif component == "vae_decoder":
                for tile_h, tile_w in _VAE_DECODER_TILES:
                    slug = f"{tile_w}x{tile_h}"
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae_decoder", slug),
                            lambda h=tile_h, w=tile_w, s=slug: self._wrap_built_graph(
                                build_vae_decoder(
                                    self._load_vae_config(),
                                    tile_size=(h, w),
                                    **self.weight_options["vae_decoder"],
                                ),
                                bucket=f"{w}:{h}",
                                bucket_slug=s,
                            ),
                        )
                    )
            elif component == "vae_encoder":
                for tile_h, tile_w in _VAE_ENCODER_TILES:
                    slug = f"{tile_w}x{tile_h}"
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae_encoder", slug),
                            lambda h=tile_h, w=tile_w, s=slug: self._wrap_built_graph(
                                build_vae_encoder(
                                    self._load_vae_config(),
                                    tile_size=(h, w),
                                    **self.weight_options["vae_encoder"],
                                ),
                                bucket=f"{w}:{h}",
                                bucket_slug=s,
                            ),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Flux3WeightResolver:
        return Flux3WeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: Flux3WeightResolver,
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
    """Build and materialize FLUX 3 Image Klein's CraftBundle; the pipeline owns publication."""
    pipeline = Flux3CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


__all__ = [
    "COMPONENTS",
    "TRANSFORMER_COMPONENTS",
    "Flux3CraftPipeline",
    "build_options",
    "export_craft_bundle",
]
