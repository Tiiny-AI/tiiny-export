"""Craft export pipeline for Fun-ASR-Nano."""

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

from .config import FunASRNanoCraftConfig
from .graph import build_funasr_nano_graph
from .specs import ALL_FUNASR_COMPONENTS, quantization_options
from .weights import FunASRNanoWeightResolver


ALL_COMPONENTS = ALL_FUNASR_COMPONENTS
ENCODER_BUCKETS = (128, 256, 512, 1024, 2048)
LLM_BUCKETS = (256, 1)


def _normalize_component(name: str) -> str:
    return "audio_encoder" if name == "encoder" else name


class FunASRNanoCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str | None = None,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        encoder_buckets: Sequence[int] = ENCODER_BUCKETS,
        llm_buckets: Sequence[int] = LLM_BUCKETS,
        context_length: int = 8192,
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
        raw_components = ALL_COMPONENTS if components is None else tuple(components)
        self.components = tuple(_normalize_component(c) for c in raw_components)
        self.encoder_buckets = tuple(int(b) for b in encoder_buckets)
        self.llm_buckets = tuple(int(b) for b in llm_buckets)
        self.context_length = int(context_length)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        self.cache_hmfp = bool(cache_hmfp)
        self._bucket_filter = None if buckets is None else tuple(str(b) for b in buckets)
        all_buckets = {
            "audio_encoder": tuple(BucketSpec(seq, {"seq_len": seq}) for seq in self.encoder_buckets),
            "llm": tuple(BucketSpec(seq, {"seq_len": seq}) for seq in self.llm_buckets),
        }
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
            "encoder_buckets": list(self.encoder_buckets),
            "llm_buckets": list(self.llm_buckets),
            "context_length": self.context_length,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> FunASRNanoCraftConfig:
        return FunASRNanoCraftConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return FunASRNanoWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def _graph_name(self, component: str, spec: BucketSpec) -> str:
        if component == "audio_encoder":
            return format_graph_name(self.model_name, "audio_encoder", str(spec.params["seq_len"]))
        if component == "llm":
            return format_graph_name(self.model_name, f"llm_{self.context_length}", str(spec.params["seq_len"]))
        raise KeyError(f"Unknown Fun-ASR-Nano Craft component: {component}")

    def _build_component_bucket(self, component: str, spec: BucketSpec) -> CraftGraphSpec:
        q = self._quant_opts[component]
        return build_funasr_nano_graph(
            model_name=self.model_name,
            component=component,
            spec=spec,
            cfg=self.craft_config,
            context_length=self.context_length,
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
    buckets: tuple[str | int, ...] | list[str | int] | None = None,
    encoder_buckets: Sequence[int] = ENCODER_BUCKETS,
    llm_buckets: Sequence[int] = LLM_BUCKETS,
    context_length: int = 8192,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
    cache_hmfp: bool = True,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = FunASRNanoCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        encoder_buckets=encoder_buckets,
        llm_buckets=llm_buckets,
        context_length=context_length,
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
