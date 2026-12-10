"""Export and compile SenseNova Craft graphs under one shared unified_model weight package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir
from safetensors.torch import save_file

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
from tiiny_export.exporters.image_gen.sensenova.specs import MODELS

from .graph import (
    ComponentGraph,
    build_dynamic_image_llm,
    build_image_condition_prefill,
    build_text_llm,
)
from .model import SenseNovaModelConfig, compute_rotary_embeddings
from .specs import NPU_COMPONENTS, dynamic_image_capacity, quantization_options
from .weights import SenseNovaWeightResolver


DEFAULT_COMPONENTS = ("text_prefill", "text_decode", "image_condition_prefill", "image_llm_core")
_MODEL_CONFIG = MODELS["sensenova_u1_5_8b_mot_sft"]
_TEXT_SEQUENCE_LENGTH = _MODEL_CONFIG.text_sequence_length
_CONDITION_SEQUENCE_LENGTH = (
    _MODEL_CONFIG.reference_max_pixels // (_MODEL_CONFIG.patch_size * _MODEL_CONFIG.merge_size) ** 2
)
_CACHE_CAPACITY = _MODEL_CONFIG.cache_capacity
_MAX_IMAGE_TOKENS = _MODEL_CONFIG.max_image_tokens
_IMAGE_BUCKETS = (dynamic_image_capacity(_MODEL_CONFIG),)


def build_options(component: str) -> tir.BuildOptions:
    if component not in NPU_COMPONENTS:
        raise ValueError(f"unknown SenseNova component: {component}")
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=2,
    )


class SenseNovaCraftPipeline(CraftExportPipeline):
    """Declare SenseNova unified_model Craft graphs (text prefill/decode, condition prefill, image MoT)."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "sensenova_u1_5_8b_mot_sft",
        components: tuple[str, ...] = DEFAULT_COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(NPU_COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of SenseNova NPU components")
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

    def _load_model_config(self) -> SenseNovaModelConfig:
        raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        return SenseNovaModelConfig.from_dict(raw)

    def _wrap_built_graph(self, built: ComponentGraph, *, bucket: str | int) -> CraftGraphSpec:
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.name),
            weight_group="unified_model",
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_prefill":
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name, f"text_prefill_{_CACHE_CAPACITY}_{_TEXT_SEQUENCE_LENGTH}"
                        ),
                        lambda: self._wrap_built_graph(
                            build_text_llm(
                                self._load_model_config(),
                                component="text_prefill",
                                sequence_length=_TEXT_SEQUENCE_LENGTH,
                                cache_capacity=_CACHE_CAPACITY,
                                **self.weight_options["text_prefill"],
                            ),
                            bucket="__default__",
                        ),
                    )
                )
            elif component == "text_decode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"text_decode_{_CACHE_CAPACITY}_1"),
                        lambda: self._wrap_built_graph(
                            build_text_llm(
                                self._load_model_config(),
                                component="text_decode",
                                sequence_length=1,
                                cache_capacity=_CACHE_CAPACITY,
                                **self.weight_options["text_decode"],
                            ),
                            bucket="__default__",
                        ),
                    )
                )
            elif component == "image_condition_prefill":
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name,
                            f"image_condition_prefill_{_CACHE_CAPACITY}_{_CONDITION_SEQUENCE_LENGTH}",
                        ),
                        lambda: self._wrap_built_graph(
                            build_image_condition_prefill(
                                self._load_model_config(),
                                sequence_length=_CONDITION_SEQUENCE_LENGTH,
                                cache_capacity=_CACHE_CAPACITY,
                                **self.weight_options["image_condition_prefill"],
                            ),
                            bucket="__default__",
                        ),
                    )
                )
            elif component in ("image_llm_core", "denoiser"):
                for cap in _IMAGE_BUCKETS:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"{component}_{cap}_cacheconcat"),
                            lambda comp=component, c=cap: self._wrap_built_graph(
                                build_dynamic_image_llm(
                                    self._load_model_config(),
                                    component=comp,
                                    image_token_capacity=c,
                                    cache_capacity=_CACHE_CAPACITY,
                                    export_core=comp == "image_llm_core",
                                    **self.weight_options[comp],
                                ),
                                bucket=c,
                            ),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> SenseNovaWeightResolver:
        del weight_group
        return SenseNovaWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        cfg = self._load_model_config()
        return {
            "token_embedding.safetensors": LookupAsset(
                "language_model.model.embed_tokens.weight",
                (cfg.vocab_size, cfg.hidden_size),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: SenseNovaWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "unified_model":
            return {}
        root = Path(bundle_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        written = materialize_lookup_assets(resolver, self.lookup_assets(), root)
        cfg = self._load_model_config()
        max_len = _CACHE_CAPACITY + max(_MAX_IMAGE_TOKENS, max(_IMAGE_BUCKETS))
        rotary = compute_rotary_embeddings(cfg, max_sequence_length=max_len)
        save_file(rotary, str(root / "rotary_embedding.safetensors"))
        written["rotary_embedding.safetensors"] = "rotary_embedding.safetensors"
        return {self.components[0]: written}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options: Any,
) -> CraftBundle:
    """Build and materialize SenseNova's unified_model CraftBundle; the pipeline owns publication."""
    pipeline = SenseNovaCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
