"""Anima native Craft pipeline built on CraftExportPipeline."""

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

from ..specs import (
    MODELS,
    dynamic_image_capacity,
    dynamic_max_position_size,
    parse_size,
)
from .graph import build_text_encoder, build_transformer, build_vae
from .specs import quantization_options
from .text_encoder import AdapterConfig, TextConfig
from .transformer import DEFAULT_STREAM_SCALE, TransformerConfig
from .vae import VAEConfig
from .weights import AnimaWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
_MODEL_CONFIG = MODELS["anima"]
_IMAGE_TOKEN_CAPACITIES = (dynamic_image_capacity(_MODEL_CONFIG),)
_MAX_POSITION_SIZE = dynamic_max_position_size(_MODEL_CONFIG)
_VAE_TILE_SIZES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.vae_tile_sizes)
_WEIGHT_GROUP_CHECKPOINT_DIRS: dict[str, tuple[str, ...]] = {
    "text_encoder": ("text_encoder", "transformer"),
    "transformer": ("transformer",),
    "vae": ("vae",),
}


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


class AnimaCraftPipeline(CraftExportPipeline):
    """Declare Anima text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "anima",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of Anima components")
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
        return TextConfig.from_dict(json.loads((self.model_dir / "text_encoder" / "config.json").read_text("utf-8")))

    def _load_adapter_config(self) -> AdapterConfig:
        return AdapterConfig.from_dict(json.loads((self.model_dir / "transformer" / "config.json").read_text("utf-8")))

    def _load_transformer_config(self) -> TransformerConfig:
        return TransformerConfig.from_dict(
            json.loads((self.model_dir / "transformer" / "config.json").read_text("utf-8"))
        )

    def _load_vae_config(self) -> VAEConfig:
        return VAEConfig.from_dict(json.loads((self.model_dir / "vae" / "config.json").read_text("utf-8")))

    def _wrap_built_graph(self, built, *, bucket: str, graph_name: str) -> CraftGraphSpec:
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

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        ctx_len = _MODEL_CONFIG.context_length
        seq_len = _MODEL_CONFIG.input_sequence_length
        if "text_encoder" in self.components:
            graph_name = format_graph_name(self.model_name, "text_encoder", f"ctx{ctx_len}_seq{seq_len}")
            entries.append(
                GraphEntry(
                    graph_name,
                    lambda name=graph_name: self._wrap_built_graph(
                        build_text_encoder(
                            self._load_text_config(),
                            self._load_adapter_config(),
                            context_length=ctx_len,
                            input_sequence_length=seq_len,
                            **self.weight_options["text_encoder"],
                        ),
                        bucket="__default__",
                        graph_name=name,
                    ),
                )
            )
        if "transformer" in self.components:
            for capacity in _IMAGE_TOKEN_CAPACITIES:
                graph_name = format_graph_name(self.model_name, "transformer", f"ctx{ctx_len}_dynamic_{capacity}")
                bucket = f"dynamic_{capacity}"
                entries.append(
                    GraphEntry(
                        graph_name,
                        lambda cap=capacity, key=bucket, name=graph_name: self._wrap_built_graph(
                            build_transformer(
                                self._load_transformer_config(),
                                image_token_capacity=cap,
                                max_position_size=_MAX_POSITION_SIZE,
                                context_length=ctx_len,
                                stream_scale=DEFAULT_STREAM_SCALE,
                                **self.weight_options["transformer"],
                            ),
                            bucket=key,
                            graph_name=name,
                        ),
                    )
                )
        if "vae" in self.components:
            for tile_h, tile_w in _VAE_TILE_SIZES:
                graph_name = format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}")
                bucket = f"{tile_w}:{tile_h}"
                entries.append(
                    GraphEntry(
                        graph_name,
                        lambda th=tile_h, tw=tile_w, key=bucket, name=graph_name: self._wrap_built_graph(
                            build_vae(
                                self._load_vae_config(),
                                tile_size=(th, tw),
                                **self.weight_options["vae"],
                            ),
                            bucket=key,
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
    ) -> AnimaWeightResolver:
        return AnimaWeightResolver(
            self.model_dir,
            registry,
            component=weight_group,
            checkpoint_dirs=_WEIGHT_GROUP_CHECKPOINT_DIRS[weight_group],
            cache_dir=params_cache_dir,
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        text_cfg = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        tr_cfg = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        return {
            _MODEL_CONFIG.embeddings["qwen_token_embedding.safetensors"]: LookupAsset(
                source="embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            ),
            _MODEL_CONFIG.embeddings["t5xxl_token_embedding.safetensors"]: LookupAsset(
                source="llm_adapter.embed.weight",
                shape=(int(tr_cfg.get("adapter_vocab_size", 32128)), int(tr_cfg.get("adapter_dim", 1024))),
            ),
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: AnimaWeightResolver,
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
    **options,
):
    """Build and materialize Anima's CraftBundle; the pipeline owns publication."""
    pipeline = AnimaCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
