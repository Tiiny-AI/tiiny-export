"""Export and compile HiDream-O1-Image Dev Craft graphs (prefill, denoiser, reference, vision)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir
import torch
from safetensors.torch import save_file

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
from tiiny_export.exporters.image_gen.hidream_o1_image.specs import MODELS

from .denoiser import DenoiserConfig
from .graph import (
    build_denoiser,
    build_reference_denoiser,
    build_reference_text_prefill,
    build_text_prefill,
    build_vision,
    hidream_cached_capacities,
)
from .specs import COMPONENTS, DENOISER_COMPONENTS, quantization_options
from .vision import VisionConfig
from .weights import HiDreamWeightResolver


_MODEL_CONFIG = MODELS["hidream_o1_image_dev"]
_TEXT_SEQUENCE_LENGTH = _MODEL_CONFIG.text_sequence_length
_REFERENCE_PREFIX_CAPACITY = _MODEL_CONFIG.reference_prefix_capacity
_IMAGE_TOKEN_BUCKETS = (max(_MODEL_CONFIG.image_token_buckets),)
_REFERENCE_IMAGE_TOKEN_BUCKETS = (
    max(_MODEL_CONFIG.reference_image_token_buckets, key=lambda pair: pair[0] + pair[1]),
)
_MAX_PATCH_TOKENS = _MODEL_CONFIG.vision_patch_token_capacity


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
        flash_attention=2,
        llm_opt=False,
    )


class HiDreamO1CraftPipeline(CraftExportPipeline):
    """Declare HiDream-O1-Image Dev text_prefill, denoiser, reference, and vision Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "hidream_o1_image_dev",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of HiDream components")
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

    def _load_root_config(self) -> dict[str, Any]:
        return json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))

    def _load_denoiser_config(self) -> DenoiserConfig:
        return DenoiserConfig.from_dict(self._load_root_config())

    def _load_vision_config(self) -> VisionConfig:
        return VisionConfig.from_dict(self._load_root_config())

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str | int, weight_group: str) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.name),
            weight_group=weight_group,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_text_prefill_spec(self) -> CraftGraphSpec:
        built = build_text_prefill(
            self._load_denoiser_config(),
            text_sequence_length=_TEXT_SEQUENCE_LENGTH,
            image_token_capacity=max(_IMAGE_TOKEN_BUCKETS),
            **self.weight_options["text_prefill"],
        )
        return self._wrap_built_graph(built, bucket="__default__", weight_group="denoiser")

    def _build_denoiser_spec(self, capacity: int) -> CraftGraphSpec:
        built = build_denoiser(
            self._load_denoiser_config(),
            text_sequence_length=_TEXT_SEQUENCE_LENGTH,
            image_token_capacity=capacity,
            **self.weight_options["denoiser"],
        )
        return self._wrap_built_graph(built, bucket=capacity, weight_group="denoiser")

    def _build_reference_text_prefill_spec(self) -> CraftGraphSpec:
        max_tgt, max_ref = max(_REFERENCE_IMAGE_TOKEN_BUCKETS, key=lambda pair: pair[0] + pair[1])
        built = build_reference_text_prefill(
            self._load_denoiser_config(),
            text_sequence_length=_REFERENCE_PREFIX_CAPACITY,
            target_image_token_capacity=max_tgt,
            reference_image_token_capacity=max_ref,
            **self.weight_options["reference_text_prefill"],
        )
        return self._wrap_built_graph(built, bucket="__default__", weight_group="denoiser")

    def _build_reference_denoiser_spec(self, target_capacity: int, reference_capacity: int) -> CraftGraphSpec:
        built = build_reference_denoiser(
            self._load_denoiser_config(),
            text_sequence_length=_REFERENCE_PREFIX_CAPACITY,
            target_image_token_capacity=target_capacity,
            reference_image_token_capacity=reference_capacity,
            **self.weight_options["reference_denoiser"],
        )
        return self._wrap_built_graph(built, bucket=target_capacity, weight_group="denoiser")

    def _build_vision_spec(self) -> CraftGraphSpec:
        built = build_vision(
            self._load_vision_config(),
            max_patch_tokens=_MAX_PATCH_TOKENS,
            **self.weight_options["vision"],
        )
        return self._wrap_built_graph(built, bucket="__default__", weight_group="vision")

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_prefill":
                _, _, cache_cap = hidream_cached_capacities(
                    prefix_length=_TEXT_SEQUENCE_LENGTH,
                    pixel_capacity=max(_IMAGE_TOKEN_BUCKETS),
                )
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"text_prefill_t{_TEXT_SEQUENCE_LENGTH}_c{cache_cap}"),
                        self._build_text_prefill_spec,
                    )
                )
            elif component == "denoiser":
                for cap in _IMAGE_TOKEN_BUCKETS:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"denoiser_t{_TEXT_SEQUENCE_LENGTH}_i{cap}"),
                            lambda c=cap: self._build_denoiser_spec(c),
                        )
                    )
            elif component == "reference_text_prefill":
                max_tgt, max_ref = max(_REFERENCE_IMAGE_TOKEN_BUCKETS, key=lambda pair: pair[0] + pair[1])
                _, _, ref_cache_cap = hidream_cached_capacities(
                    prefix_length=_REFERENCE_PREFIX_CAPACITY,
                    pixel_capacity=max_tgt + max_ref,
                )
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name,
                            f"reference_text_prefill_t{_REFERENCE_PREFIX_CAPACITY}_c{ref_cache_cap}",
                        ),
                        self._build_reference_text_prefill_spec,
                    )
                )
            elif component == "reference_denoiser":
                for tgt, ref in _REFERENCE_IMAGE_TOKEN_BUCKETS:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, f"reference_denoiser_t{_REFERENCE_PREFIX_CAPACITY}_i{tgt}_r{ref}"
                            ),
                            lambda t=tgt, r=ref: self._build_reference_denoiser_spec(t, r),
                        )
                    )
            elif component == "vision":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"vision_p{_MAX_PATCH_TOKENS}"),
                        self._build_vision_spec,
                    )
                )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> HiDreamWeightResolver:
        del weight_group
        return HiDreamWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        assets: dict[str, LookupAsset] = {}
        if any(comp in self.components for comp in DENOISER_COMPONENTS):
            cfg = self._load_denoiser_config()
            assets["token_embedding.safetensors"] = LookupAsset(
                "model.language_model.embed_tokens.weight",
                (cfg.vocab_size, cfg.hidden_size),
            )
        return assets

    def materialize_assets(
        self,
        weight_group: str,
        resolver: HiDreamWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group == "denoiser":
            decl = self.lookup_assets().get("token_embedding.safetensors")
            if decl is None:
                return {}
            return {
                "denoiser": materialize_lookup_assets(
                    resolver, {"token_embedding.safetensors": decl}, bundle_root
                )
            }
        if weight_group == "vision":
            root = Path(bundle_root).resolve()
            root.mkdir(parents=True, exist_ok=True)
            weight = (
                torch.from_numpy(resolver.read_checkpoint("model.visual.patch_embed.proj.weight").copy())
                .to(torch.float16)
                .contiguous()
            )
            bias = (
                torch.from_numpy(resolver.read_checkpoint("model.visual.patch_embed.proj.bias").copy())
                .to(torch.float16)
                .contiguous()
            )
            if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
                raise ValueError("HiDream vision patch_embed tensors must be finite")
            save_file({"weight": weight, "bias": bias}, str(root / "vision_patch_embed.safetensors"))
            return {"vision": {"vision_patch_embed.safetensors": "vision_patch_embed.safetensors"}}
        return {}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
):
    """Build and materialize HiDream-O1-Image Dev's CraftBundle; the pipeline owns publication."""
    pipeline = HiDreamO1CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
