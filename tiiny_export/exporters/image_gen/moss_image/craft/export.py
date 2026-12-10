"""MOSS Image native Craft pipeline built on CraftExportPipeline."""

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

from ..specs import MODELS, parse_size
from .graph import build_text_encoder, build_transformer, build_vae
from .specs import dynamic_joint_length, quantization_options
from .text_encoder import TextConfig, TextProjectionConfig
from .transformer import UNCOND_SKIP_LAYER, TransformerConfig
from .vae import VAEConfig
from .weights import MOSSImageWeightResolver


COMPONENTS = ("text_encoder", "transformer", "transformer_uncond", "vae")
_MODEL_CONFIG = MODELS["moss_image_base"]
_TEXT_LENGTH = _MODEL_CONFIG.text_prefill_length
_MAX_TEXT_LENGTH = _MODEL_CONFIG.max_text_sequence_length
_DEFAULT_JOINT_LENGTHS = (dynamic_joint_length(_MODEL_CONFIG),)
_DEFAULT_ROPE_EXTENT = (
    max(parse_size(size)[1] // 16 for size in _MODEL_CONFIG.image_sizes),
    max(parse_size(size)[0] // 16 for size in _MODEL_CONFIG.image_sizes),
)
_DEFAULT_VAE_TILE_SIZES = tuple((parse_size(size)[1], parse_size(size)[0]) for size in _MODEL_CONFIG.vae_tile_sizes)
_WEIGHT_GROUP_CHECKPOINT_DIRS: dict[str, tuple[str, ...]] = {
    "text_encoder": ("text_encoder", "transformer"),
    "transformer": ("transformer",),
    "vae": ("vae",),
}


def build_options(component: str, *, bits: int = 8) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    ncore = 1 if component == "vae" and bits == 4 else 2
    return tir.BuildOptions(
        ncore=ncore,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class MOSSImageCraftPipeline(CraftExportPipeline):
    """Declare MOSS Image text_encoder, transformer, transformer_uncond, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "moss_image_base",
        components: tuple[str, ...] = COMPONENTS,
        joint_lengths: tuple[int, ...] = _DEFAULT_JOINT_LENGTHS,
        rope_extent: tuple[int, int] = _DEFAULT_ROPE_EXTENT,
        vae_tile_sizes: tuple[tuple[int, int], ...] = _DEFAULT_VAE_TILE_SIZES,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        lengths = tuple(int(v) for v in joint_lengths)
        tiles = tuple((int(h), int(w)) for h, w in vae_tile_sizes)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of MOSS Image components")
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("joint_lengths must be nonempty and unique")
        if not tiles or len(set(tiles)) != len(tiles):
            raise ValueError("vae_tile_sizes must be nonempty and unique")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.components = selected
        self.joint_lengths = lengths
        self.rope_extent = (int(rope_extent[0]), int(rope_extent[1]))
        self.vae_tile_sizes = tiles
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "joint_lengths": list(self.joint_lengths),
            "rope_extent": list(self.rope_extent),
            "vae_tile_sizes": [list(size) for size in self.vae_tile_sizes],
            "weight_options": self.weight_options,
        }

    def _load_text_config(self) -> TextConfig:
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        return TextConfig.from_dict(raw)

    def _load_text_projection_config(self) -> TextProjectionConfig:
        raw = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        return TextProjectionConfig.from_dict(raw)

    def _load_dit_config(self) -> TransformerConfig:
        raw = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        return TransformerConfig.from_dict(raw)

    def _load_vae_config(self) -> VAEConfig:
        raw = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        return VAEConfig.from_dict(raw)

    def _wrap_built_graph(
        self,
        built: ComponentGraph,
        *,
        bucket: str,
        name: str,
        weight_group: str,
        bits: int,
    ) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=name,
            weight_group=weight_group,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component, bits=bits),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "text_encoder" in self.components:
            name = format_graph_name(self.model_name, "text_encoder", f"{_TEXT_LENGTH}")
            opts = self.weight_options["text_encoder"]
            entries.append(
                GraphEntry(
                    name,
                    lambda graph_name=name, wopts=opts: self._wrap_built_graph(
                        build_text_encoder(
                            self._load_text_config(),
                            self._load_text_projection_config(),
                            text_length=_TEXT_LENGTH,
                            **wopts,
                        ),
                        bucket=str(_TEXT_LENGTH),
                        name=graph_name,
                        weight_group="text_encoder",
                        bits=wopts["bits"],
                    ),
                )
            )
        if "transformer" in self.components:
            opts = self.weight_options["transformer"]
            for length in self.joint_lengths:
                name = format_graph_name(self.model_name, "transformer", f"joint_{length}")
                entries.append(
                    GraphEntry(
                        name,
                        lambda seq=length, graph_name=name, wopts=opts: self._wrap_built_graph(
                            build_transformer(
                                self._load_dit_config(),
                                joint_length=seq,
                                max_text_length=_MAX_TEXT_LENGTH,
                                rope_extent=self.rope_extent,
                                skip_layer=None,
                                **wopts,
                            ),
                            bucket=str(seq),
                            name=graph_name,
                            weight_group="transformer",
                            bits=wopts["bits"],
                        ),
                    )
                )
        if "transformer_uncond" in self.components:
            opts = self.weight_options["transformer"]
            for length in self.joint_lengths:
                name = format_graph_name(
                    self.model_name, "transformer_uncond", f"joint_{length}_skip{UNCOND_SKIP_LAYER}"
                )
                entries.append(
                    GraphEntry(
                        name,
                        lambda seq=length, graph_name=name, wopts=opts: self._wrap_built_graph(
                            build_transformer(
                                self._load_dit_config(),
                                joint_length=seq,
                                max_text_length=_MAX_TEXT_LENGTH,
                                rope_extent=self.rope_extent,
                                skip_layer=UNCOND_SKIP_LAYER,
                                **wopts,
                            ),
                            bucket=str(seq),
                            name=graph_name,
                            weight_group="transformer",
                            bits=wopts["bits"],
                        ),
                    )
                )
        if "vae" in self.components:
            opts = self.weight_options["vae"]
            for tile_h, tile_w in self.vae_tile_sizes:
                name = format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}")
                entries.append(
                    GraphEntry(
                        name,
                        lambda th=tile_h, tw=tile_w, graph_name=name, wopts=opts: self._wrap_built_graph(
                            build_vae(self._load_vae_config(), tile_size=(th, tw), **wopts),
                            bucket=f"{tw}:{th}",
                            name=graph_name,
                            weight_group="vae",
                            bits=wopts["bits"],
                        ),
                    )
                )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> MOSSImageWeightResolver:
        return MOSSImageWeightResolver(
            self.model_dir,
            registry,
            checkpoint_dirs=_WEIGHT_GROUP_CHECKPOINT_DIRS[weight_group],
            cache_dir=params_cache_dir,
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: MOSSImageWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "text_encoder":
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        assets = materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)
        text_config_path = Path(bundle_root) / "text_config.json"
        text_config_path.write_text(json.dumps(text_cfg, indent=2) + "\n", encoding="utf-8")
        assets["text_config.json"] = "text_config.json"
        return {"text_encoder": assets}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
):
    """Build and materialize MOSS Image's CraftBundle; the pipeline owns publication."""
    pipeline = MOSSImageCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
