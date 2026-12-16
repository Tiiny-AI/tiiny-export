"""Native Craft export pipeline for VibeVoice-1.5B."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import CraftExportPipeline, GraphEntry, format_graph_name

from ..specs import (
    DIFFUSION_STEPS,
    LANGUAGE_CONTEXT_LENGTH,
    LANGUAGE_PREFILL_LENGTHS,
    PACKAGE_NAME,
)
from .config import VibeVoiceCraftConfig
from .graph import (
    build_acoustic_connector,
    build_acoustic_decoder,
    build_acoustic_encoder,
    build_diffusion_sampler,
    build_language_model,
    build_speech_feedback,
)
from .specs import ALL_VIBEVOICE_COMPONENTS, component_bucket_specs, quantization_options


__all__ = [
    "VibeVoiceCraftPipeline",
    "export_craft_bundle",
]


class VibeVoiceCraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs for VibeVoice-1.5B."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = PACKAGE_NAME,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        context_length: int = LANGUAGE_CONTEXT_LENGTH,
        language_lengths: tuple[int, ...] | list[int] | None = None,
        diffusion_steps: int = DIFFUSION_STEPS,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = ALL_VIBEVOICE_COMPONENTS if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(ALL_VIBEVOICE_COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {ALL_VIBEVOICE_COMPONENTS}")
        self.components = selected
        self.context_length = int(context_length)
        self.language_lengths = (
            (*reversed(LANGUAGE_PREFILL_LENGTHS), 1)
            if language_lengths is None
            else tuple(int(v) for v in language_lengths)
        )
        self.diffusion_steps = int(diffusion_steps)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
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
            "context_length": self.context_length,
            "language_lengths": list(self.language_lengths),
            "diffusion_steps": self.diffusion_steps,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> VibeVoiceCraftConfig:
        return VibeVoiceCraftConfig.from_model_dir(self.model_dir)

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "language_model" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "language_model",
                        f"{self.context_length}_cfg2"
                        if spec.key == "cfg2"
                        else f"{self.context_length}_{int(spec.params['length'])}",
                    ),
                    build=lambda s=spec: build_language_model(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        context_length=self.context_length,
                        quant_bits=self._quant_opts["language_model"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["language_model"]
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
        if "acoustic_tokenizer.encoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "acoustic_tokenizer_encoder"),
                    build=lambda s=spec: build_acoustic_encoder(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["acoustic_tokenizer.encoder"],
                    ),
                )
                for spec in self._component_buckets["acoustic_tokenizer.encoder"]
            )
        if "speech_feedback" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "speech_feedback"),
                    build=lambda s=spec: build_speech_feedback(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["speech_feedback"],
                    ),
                )
                for spec in self._component_buckets["speech_feedback"]
            )
        if "acoustic_tokenizer.decoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "acoustic_tokenizer_decoder"),
                    build=lambda s=spec: build_acoustic_decoder(
                        cfg=self.craft_config,
                        model_name=self.model_name,
                        spec=s,
                        quant_bits=self._quant_opts["acoustic_tokenizer.decoder"],
                    ),
                )
                for spec in self._component_buckets["acoustic_tokenizer.decoder"]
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
    context_length: int = LANGUAGE_CONTEXT_LENGTH,
    language_lengths: tuple[int, ...] | list[int] | None = None,
    diffusion_steps: int = DIFFUSION_STEPS,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    int8: bool | None = None,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    """Build and materialize a VibeVoice CraftBundle for BaseComponentPipelineExporter."""
    pipeline = VibeVoiceCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        context_length=context_length,
        language_lengths=language_lengths,
        diffusion_steps=diffusion_steps,
        weight_bits=weight_bits,
        act_bits=act_bits,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
