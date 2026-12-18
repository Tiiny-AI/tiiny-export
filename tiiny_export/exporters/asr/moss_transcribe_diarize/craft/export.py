"""Craft export pipeline for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
)

from .config import MossCraftConfig
from .graph import build_moss_transcribe_diarize_graph
from .specs import ALL_MOSS_COMPONENTS, quantization_options


def _normalize_component(name: str) -> str:
    return "encoder_transformer" if name == "encoder" else name


class MossTranscribeDiarizeCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "moss_transcribe_diarize",
        components: Sequence[str] | None = None,
        encoder_buckets: Sequence[int] = (256, 512, 1024, 1536),
        llm_buckets: Sequence[int] = (512, 1),
        context_length: int = 8192,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict | None = None,
        bits: int | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        raw_components = ALL_MOSS_COMPONENTS if components is None else tuple(components)
        self.components = tuple(_normalize_component(c) for c in raw_components)
        self.encoder_buckets = tuple(int(b) for b in encoder_buckets)
        self.llm_buckets = tuple(int(b) for b in llm_buckets)
        self.context_length = int(context_length)
        self.weight_bits = weight_bits if weight_bits is not None else bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        self.cache_hmfp = bool(cache_hmfp)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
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

    @cached_property
    def craft_config(self) -> MossCraftConfig:
        return MossCraftConfig.from_model_dir(self.model_dir)

    def _build_component_bucket(self, component: str, spec: BucketSpec) -> CraftGraphSpec:
        q = self._quant_opts[component]
        return build_moss_transcribe_diarize_graph(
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
        entries: list[GraphEntry] = []
        if "encoder_transformer" in self.components and self.encoder_buckets:
            for pos in self.encoder_buckets:
                spec = BucketSpec(pos, {"seq_len": pos})
                entries.append(
                    GraphEntry(
                        name=f"{self.model_name}_whisper_transformer_{pos}",
                        build=lambda s=spec: self._build_component_bucket("encoder_transformer", s),
                    )
                )
        if "llm" in self.components:
            for seq in self.llm_buckets:
                spec = BucketSpec(seq, {"seq_len": seq})
                entries.append(
                    GraphEntry(
                        name=f"{self.model_name}_llm_{self.context_length}_{seq}",
                        build=lambda s=spec: self._build_component_bucket("llm", s),
                    )
                )
        return entries


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: Sequence[str] | None = None,
    encoder_buckets: Sequence[int] = (256, 512, 1024, 1536),
    llm_buckets: Sequence[int] = (512, 1),
    context_length: int = 8192,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    bits: int | None = None,
    cache_hmfp: bool = True,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = MossTranscribeDiarizeCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        encoder_buckets=encoder_buckets,
        llm_buckets=llm_buckets,
        context_length=context_length,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
        bits=bits,
        cache_hmfp=cache_hmfp,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
