"""Craft export pipeline for Whisper-large-v3-turbo."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    GraphEntry,
    format_graph_name,
)

from ..specs import WHISPER_DECODER_CACHE_LENGTH, WHISPER_ENCODER_POSITIONS
from .config import WhisperCraftConfig
from .graph import build_whisper_graph
from .specs import ALL_WHISPER_COMPONENTS, quantization_options


ALL_COMPONENTS = ALL_WHISPER_COMPONENTS
DECODER_BUCKETS = (256, 1)


class WhisperCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str | None = None,
        components: tuple[str, ...] | list[str] | None = None,
        encoder_positions: int = WHISPER_ENCODER_POSITIONS,
        decoder_buckets: Sequence[int] = DECODER_BUCKETS,
        cache_length: int = WHISPER_DECODER_CACHE_LENGTH,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict | None = None,
        int8: bool | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            model_name=model_name or Path(model_dir).name.lower().replace("-", "_").replace(".", "_"),
        )
        self.components = ALL_COMPONENTS if components is None else tuple(components)
        self.encoder_positions = int(encoder_positions)
        self.decoder_buckets = tuple(int(b) for b in decoder_buckets)
        self.cache_length = int(cache_length)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        self.cache_hmfp = bool(cache_hmfp)
        all_buckets = {
            "encoder": (BucketSpec(self.encoder_positions, {"seq_len": self.encoder_positions}),),
            "decoder": tuple(BucketSpec(seq, {"seq_len": seq}) for seq in self.decoder_buckets),
        }
        self._component_buckets = {comp: all_buckets[comp] for comp in self.components}

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "encoder_positions": self.encoder_positions,
            "decoder_buckets": list(self.decoder_buckets),
            "cache_length": self.cache_length,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }

    @cached_property
    def craft_config(self) -> WhisperCraftConfig:
        return WhisperCraftConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def _graph_name(self, component: str, spec: BucketSpec) -> str:
        seq = int(spec.params["seq_len"])
        if component == "encoder":
            return format_graph_name(self.model_name, "encoder", str(seq))
        if component == "decoder":
            return format_graph_name(self.model_name, f"decoder_{self.cache_length}", str(seq))
        raise KeyError(f"Unknown Whisper Craft component: {component}")

    def _build_component_bucket(self, component: str, spec: BucketSpec) -> CraftGraphSpec:
        q = self._quant_opts[component]
        return build_whisper_graph(
            model_name=self.model_name,
            component=component,
            spec=spec,
            cfg=self.craft_config,
            attention_bits=q["attention_bits"],
            ffn_bits=q["ffn_bits"],
            head_bits=q["head_bits"],
            act_bits=q["act_bits"],
            cache_hmfp=self.cache_hmfp,
        )

    def graph_entries(self) -> list[GraphEntry]:
        return [
            GraphEntry(
                name=self._graph_name(component, spec),
                build=lambda c=component, s=spec: self._build_component_bucket(c, s),
            )
            for component in self.components
            for spec in self._component_buckets[component]
        ]


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: tuple[str, ...] | list[str] | None = None,
    encoder_positions: int = WHISPER_ENCODER_POSITIONS,
    decoder_buckets: Sequence[int] = DECODER_BUCKETS,
    cache_length: int = WHISPER_DECODER_CACHE_LENGTH,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
    cache_hmfp: bool = True,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = WhisperCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        encoder_positions=encoder_positions,
        decoder_buckets=decoder_buckets,
        cache_length=cache_length,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
        int8=int8,
        cache_hmfp=cache_hmfp,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
