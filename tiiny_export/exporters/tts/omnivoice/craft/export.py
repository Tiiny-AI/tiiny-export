"""Native Craft export pipeline for OmniVoice TTS."""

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

from ..specs import PACKAGE_NAME
from .codec import OmniVoiceCodecConfig
from .denoiser import OmniVoiceDenoiserConfig
from .graph import build_codec_head, build_codec_tail, build_denoiser
from .specs import ALL_OMNIVOICE_COMPONENTS, component_bucket_specs, quantization_options
from .weights import OmniVoiceCodecWeightResolver


class OmniVoiceCraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs for OmniVoice denoiser and DAC codec."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = PACKAGE_NAME,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str, ...] | list[str] | None = None,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = ALL_OMNIVOICE_COMPONENTS if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(ALL_OMNIVOICE_COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {ALL_OMNIVOICE_COMPONENTS}")
        self.components = selected
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

        all_buckets = component_bucket_specs()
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
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def denoiser_config(self) -> OmniVoiceDenoiserConfig:
        return OmniVoiceDenoiserConfig.from_model_dir(self.model_dir)

    @cached_property
    def codec_config(self) -> OmniVoiceCodecConfig:
        return OmniVoiceCodecConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        if weight_group == "denoiser":
            return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)
        if weight_group in ("codec_head", "codec_tail"):
            return OmniVoiceCodecWeightResolver(
                self.model_dir / "audio_tokenizer",
                registry,
                cache_dir=params_cache_dir,
                num_quantizers=self.codec_config.num_quantizers,
            )
        raise ValueError(f"Unknown OmniVoice weight_group: {weight_group!r}")

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "denoiser" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "denoiser", spec.key),
                    build=lambda s=spec: build_denoiser(
                        model_name=self.model_name,
                        spec=s,
                        config=self.denoiser_config,
                        quant_bits=self._quant_opts["denoiser"],
                    ),
                )
                for spec in self._component_buckets["denoiser"]
            )
        if "codec_head" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "codec_head", spec.key),
                    build=lambda s=spec: build_codec_head(
                        model_name=self.model_name,
                        spec=s,
                        config=self.codec_config,
                        quant_bits=self._quant_opts["codec_head"],
                    ),
                )
                for spec in self._component_buckets["codec_head"]
            )
        if "codec_tail" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "codec_tail", spec.key),
                    build=lambda s=spec: build_codec_tail(
                        model_name=self.model_name,
                        spec=s,
                        config=self.codec_config,
                        quant_bits=self._quant_opts["codec_tail"],
                    ),
                )
                for spec in self._component_buckets["codec_tail"]
            )
        return entries


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: tuple[str, ...] | list[str] | None = None,
    buckets: tuple[str, ...] | list[str] | None = None,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    int8: bool | None = None,
    quant_groups: dict[str, Any] | None = None,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    """Build and materialize an OmniVoice CraftBundle; BaseComponentPipelineExporter owns publication."""
    pipeline = OmniVoiceCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        weight_bits=weight_bits,
        act_bits=act_bits,
        int8=int8,
        quant_groups=quant_groups,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
