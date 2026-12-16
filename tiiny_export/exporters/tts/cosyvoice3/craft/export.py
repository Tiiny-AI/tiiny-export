"""Native Craft export pipeline for Fun-CosyVoice3 RL."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftWeightResolver,
    GraphEntry,
    format_graph_name,
)

from ..specs import CONTEXT_LENGTH, HIFT_WINDOW, MEL_BUCKETS, MODEL_TYPE, PREFILL_LENGTH
from .config import CosyVoice3CraftConfig
from .graph import build_flow, build_hift, build_language
from .specs import (
    ALL_COSYVOICE3_CRAFT_COMPONENTS,
    component_bucket_specs,
    quantization_options,
)
from .weights import (
    CosyVoice3FlowWeightResolver,
    CosyVoice3HiFTWeightResolver,
    CosyVoice3LanguageWeightResolver,
)


__all__ = [
    "CosyVoice3CraftPipeline",
    "export_craft_bundle",
]


class CosyVoice3CraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs for CosyVoice3 RL."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_type: str = MODEL_TYPE,
        model_name: str | None = None,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        language_context_length: int = CONTEXT_LENGTH,
        language_lengths: tuple[int, ...] | list[int] = (PREFILL_LENGTH, 1),
        flow_frames: tuple[int, ...] | list[int] = MEL_BUCKETS,
        flow_cache_length: int | None = None,
        hift_frames: tuple[int, ...] | list[int] = (HIFT_WINDOW,),
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        if model_type != MODEL_TYPE:
            raise ValueError(f"Unsupported CosyVoice3 model_type: {model_type!r}")
        super().__init__(model_dir=model_dir, model_name=model_name or model_type)
        self.model_type = model_type
        selected = ALL_COSYVOICE3_CRAFT_COMPONENTS if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(ALL_COSYVOICE3_CRAFT_COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {ALL_COSYVOICE3_CRAFT_COMPONENTS}")
        self.components = selected
        self.language_context_length = int(language_context_length)
        self.language_lengths = tuple(int(v) for v in language_lengths)
        self.flow_frames = tuple(int(v) for v in flow_frames)
        self.flow_cache_length = None if flow_cache_length is None else int(flow_cache_length)
        self.hift_frames = tuple(int(v) for v in hift_frames)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

        all_buckets = {
            **component_bucket_specs(),
            "language": tuple(BucketSpec(v, {"length": v}) for v in self.language_lengths),
            "flow": tuple(BucketSpec(n, {"frames": n}) for n in self.flow_frames),
            "hift": tuple(BucketSpec(n, {"frames": n}) for n in self.hift_frames),
        }
        self._bucket_filter = None if buckets is None else tuple(str(b) for b in buckets)
        self._component_buckets: dict[str, tuple[BucketSpec, ...]] = {}
        for comp in self.components:
            specs = all_buckets[comp]
            if self._bucket_filter is not None:
                specs = tuple(spec for spec in specs if str(spec.key) in self._bucket_filter)
            self._component_buckets[comp] = specs

    def worker_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            **super().worker_kwargs(),
            "model_type": self.model_type,
            "components": list(self.components),
            "language_context_length": self.language_context_length,
            "language_lengths": list(self.language_lengths),
            "flow_frames": list(self.flow_frames),
            "flow_cache_length": self.flow_cache_length,
            "hift_frames": list(self.hift_frames),
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> CosyVoice3CraftConfig:
        return CosyVoice3CraftConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        cfg = self.craft_config
        if weight_group == "language":
            lang_q = self._quant_opts["language"]
            return CosyVoice3LanguageWeightResolver(
                self.model_dir,
                registry,
                padded_vocab_size=cfg.language.padded_vocab_size,
                balance_qk=(
                    cfg.language
                    if lang_q["attention_bits"] == 8 and lang_q["ffn_bits"] == 8 and lang_q["head_bits"] == 8
                    else None
                ),
                cache_dir=params_cache_dir,
            )
        if weight_group == "flow":
            return CosyVoice3FlowWeightResolver(
                self.model_dir,
                registry,
                flow_config=cfg.flow,
                cache_dir=params_cache_dir,
            )
        if weight_group == "hift":
            return CosyVoice3HiFTWeightResolver(
                self.model_dir,
                registry,
                cache_dir=params_cache_dir,
            )
        raise ValueError(f"Unsupported CosyVoice3 weight group: {weight_group!r}")

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "language" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "language", f"{self.language_context_length}_{int(spec.params['length'])}"
                    ),
                    build=lambda s=spec: build_language(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        language_context_length=self.language_context_length,
                        quant_bits=self._quant_opts["language"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["language"]
            )
        if "flow" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "flow_10step", str(int(spec.params["frames"]))),
                    build=lambda s=spec: build_flow(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        flow_cache_length=self.flow_cache_length,
                        quant_bits=self._quant_opts["flow"],
                    ),
                )
                for spec in self._component_buckets["flow"]
            )
        if "hift" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "hift", str(int(spec.params["frames"]))),
                    build=lambda s=spec: build_hift(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["hift"],
                    ),
                )
                for spec in self._component_buckets["hift"]
            )
        return entries


def export_craft_bundle(
    *,
    model_dir: str,
    model_type: str = MODEL_TYPE,
    model_name: str | None = None,
    output_dir: str,
    components: tuple[str, ...] | list[str] | None = None,
    buckets: tuple[str | int, ...] | list[str | int] | None = None,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    int8: bool | None = None,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    jobs: int | None = None,
    cache_dir: str | None = None,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    """Compile CosyVoice3 RL Craft components into external HMIR + HMM + weight artifacts."""
    del jobs
    return CosyVoice3CraftPipeline(
        model_dir=model_dir,
        model_type=model_type,
        model_name=model_name,
        components=components,
        buckets=buckets,
        weight_bits=weight_bits,
        act_bits=act_bits,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
    ).export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
