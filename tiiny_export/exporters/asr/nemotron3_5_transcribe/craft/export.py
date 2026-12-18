"""Craft export pipeline for Nemotron-3.5-Transcribe-30B-A4B."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    GraphEntry,
)

from ..metadata import read_metadata
from ..specs import MODEL_TYPE, MODELS, component_lengths
from ..timestamp_config import read_timestamp_config
from .graph import build_nemotron_transcribe_graph
from .specs import ALL_TRANSCRIBE_COMPONENTS, quantization_options
from .weights import NemotronTranscribeWeightResolver


ALL_COMPONENTS = ALL_TRANSCRIBE_COMPONENTS


class NemotronTranscribeCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = MODEL_TYPE,
        components: Sequence[str] = ALL_COMPONENTS,
        buckets: dict[str, Sequence[int]] | None = None,
        context_length: int = 65536,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict[str, Any] | None = None,
        bits: int | None = None,
        moe_bits: int = 4,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.components = tuple(components)
        self.context_length = int(context_length)
        self.weight_bits = weight_bits if weight_bits is not None else bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.moe_bits = int(moe_bits)
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
            moe_bits=self.moe_bits,
        )
        cfg = MODELS[MODEL_TYPE]
        self._buckets: dict[str, tuple[int, ...]] = {}
        for comp in self.components:
            if buckets is not None and comp in buckets:
                self._buckets[comp] = tuple(int(x) for x in buckets[comp])
            else:
                self._buckets[comp] = tuple(int(x) for x in component_lengths(cfg, comp))

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "buckets": {k: list(v) for k, v in self._buckets.items()},
            "context_length": self.context_length,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "moe_bits": self.moe_bits,
        }

    @cached_property
    def metadata(self) -> dict[str, Any]:
        return read_metadata(str(self.model_dir))

    @cached_property
    def timestamp_config(self) -> dict[str, Any]:
        return read_timestamp_config(str(self.model_dir))

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return NemotronTranscribeWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def _build_entry(self, component: str, length: int | str) -> CraftGraphSpec:
        q = self._quant_opts[component]
        return build_nemotron_transcribe_graph(
            model_name=self.model_name,
            component=component,
            length=length,
            metadata=None if component == "timestamp_head" else self.metadata,
            timestamp_config=self.timestamp_config if component == "timestamp_head" else None,
            context_length=self.context_length,
            bits=q["bits"],
            attention_bits=q.get("attention_bits"),
            ffn_bits=q.get("ffn_bits"),
            head_bits=q.get("head_bits"),
            act_bits=q["act_bits"],
            moe_bits=q.get("moe_bits", self.moe_bits),
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for comp in self.components:
            for length in self._buckets[comp]:
                if comp == "llm":
                    profile = "llm_mtp_verify" if length == 2 else "llm_prefill"
                    name = f"{self.model_name}_{profile}_{self.context_length}_{length}"
                else:
                    name = f"{self.model_name}_{comp}_{length}"
                entries.append(
                    GraphEntry(
                        name=name,
                        build=lambda c=comp, seq=length: self._build_entry(c, seq),
                    )
                )
        return entries


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: Sequence[str] = ALL_COMPONENTS,
    buckets: dict[str, Sequence[int]] | None = None,
    context_length: int = 65536,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    bits: int | None = None,
    moe_bits: int = 4,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = NemotronTranscribeCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        context_length=context_length,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
        bits=bits,
        moe_bits=moe_bits,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
