"""Native Craft export pipeline for VibeVoice-Realtime-0.5B."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import CraftExportPipeline, GraphEntry, format_graph_name
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

from ..specs import CACHE_CAPACITY, DIFFUSION_STEPS, TEXT_KEY_TARGET, TEXT_WINDOW
from .config import VibeVoiceRealtimeCraftConfig
from .graph import (
    build_acoustic_connector,
    build_acoustic_decoder,
    build_diffusion_sampler,
    build_text_model,
    build_tts_model,
)
from .specs import ALL_REALTIME_COMPONENTS, component_bucket_specs, quantization_options
from .weights import RealtimeTextWeightResolver


__all__ = [
    "VibeVoiceRealtimeCraftPipeline",
    "export_craft_bundle",
]


class VibeVoiceRealtimeCraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs for VibeVoice-Realtime-0.5B."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "VibeVoice-Realtime-0.5B",
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        cache_capacity: int = CACHE_CAPACITY,
        language_lengths: tuple[int, ...] | list[int] | None = None,
        diffusion_steps: int = DIFFUSION_STEPS,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        text_key_target: float = TEXT_KEY_TARGET,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = ALL_REALTIME_COMPONENTS if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(ALL_REALTIME_COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {ALL_REALTIME_COMPONENTS}")
        self.components = selected
        self.cache_capacity = int(cache_capacity)
        self.language_lengths = (
            (TEXT_WINDOW, 1) if language_lengths is None else tuple(int(v) for v in language_lengths)
        )
        self.diffusion_steps = int(diffusion_steps)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self.text_key_target = text_key_target
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

        all_buckets = component_bucket_specs(
            language_lengths=self.language_lengths,
            diffusion_steps=self.diffusion_steps,
        )
        self._bucket_filter = None if buckets is None else tuple(str(b) for b in buckets)
        if self._bucket_filter is not None:
            if not self._bucket_filter or len(set(self._bucket_filter)) != len(self._bucket_filter):
                raise ValueError("buckets must be nonempty and unique")
            valid_keys = {str(spec.key) for comp in self.components for spec in all_buckets[comp]}
            unknown = set(self._bucket_filter) - valid_keys
            if unknown:
                raise ValueError(f"unknown buckets {sorted(unknown)} for components {self.components}")

        self._component_buckets: dict[str, tuple[BucketSpec, ...]] = {}
        for comp in self.components:
            specs = all_buckets[comp]
            if self._bucket_filter is not None:
                specs = tuple(spec for spec in specs if str(spec.key) in self._bucket_filter)
            self._component_buckets[comp] = specs

    def worker_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            **super().worker_kwargs(),
            "components": list(self.components),
            "cache_capacity": self.cache_capacity,
            "language_lengths": list(self.language_lengths),
            "diffusion_steps": self.diffusion_steps,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
            "text_key_target": self.text_key_target,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> VibeVoiceRealtimeCraftConfig:
        return VibeVoiceRealtimeCraftConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self, weight_group: str, registry: BindingRegistry, params_cache_dir: Path
    ) -> CraftWeightResolver:
        if weight_group == "text_model" and self._quant_opts["text_model"]["attention_bits"] == 8 and self.cache_hmfp:
            return RealtimeTextWeightResolver(
                self.model_dir, registry, cache_dir=params_cache_dir, key_target=self.text_key_target
            )
        return super().create_resolver(weight_group, registry, params_cache_dir)

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "text_model" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "text_model", f"{self.cache_capacity}_{int(spec.params['length'])}"
                    ),
                    build=lambda s=spec: build_text_model(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        cache_capacity=self.cache_capacity,
                        quant_bits=self._quant_opts["text_model"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["text_model"]
            )
        if "tts_model" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "tts_model",
                        f"{self.cache_capacity}_cfg2"
                        if spec.key == "cfg2"
                        else f"{self.cache_capacity}_{int(spec.params['length'])}",
                    ),
                    build=lambda s=spec: build_tts_model(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        cache_capacity=self.cache_capacity,
                        quant_bits=self._quant_opts["tts_model"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["tts_model"]
            )
        if "diffusion_sampler" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "diffusion_sampler", str(int(spec.params["steps"]))),
                    build=lambda s=spec: build_diffusion_sampler(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["diffusion_sampler"],
                    ),
                )
                for spec in self._component_buckets["diffusion_sampler"]
            )
        if "acoustic_connector" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "acoustic_connector"),
                    build=lambda s=spec: build_acoustic_connector(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["acoustic_connector"],
                    ),
                )
                for spec in self._component_buckets["acoustic_connector"]
            )
        if "acoustic_decoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "acoustic_decoder"),
                    build=lambda s=spec: build_acoustic_decoder(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["acoustic_decoder"],
                    ),
                )
                for spec in self._component_buckets["acoustic_decoder"]
            )
        return entries


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: tuple[str, ...] | list[str] | None = None,
    buckets: tuple[str | int, ...] | list[str | int] | None = None,
    cache_capacity: int = CACHE_CAPACITY,
    language_lengths: tuple[int, ...] | list[int] | None = None,
    diffusion_steps: int = DIFFUSION_STEPS,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    int8: bool | None = None,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    text_key_target: float = TEXT_KEY_TARGET,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    """Build and materialize a VibeVoice-Realtime CraftBundle for BaseComponentPipelineExporter."""
    pipeline = VibeVoiceRealtimeCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        cache_capacity=cache_capacity,
        language_lengths=language_lengths,
        diffusion_steps=diffusion_steps,
        weight_bits=weight_bits,
        act_bits=act_bits,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        text_key_target=text_key_target,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
