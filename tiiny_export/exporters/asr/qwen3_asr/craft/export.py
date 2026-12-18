"""Craft export pipeline for Qwen3-ASR and Qwen3-ForcedAligner."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from safetensors import safe_open

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import BucketSpec, CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    GraphEntry,
    format_graph_name,
)

from .config import Qwen3ASRCraftConfig
from .graph import build_qwen3_asr_graph
from .specs import ALL_QWEN3_ASR_COMPONENTS, quantization_options


ALL_COMPONENTS = ALL_QWEN3_ASR_COMPONENTS
ENCODER_BUCKETS = (400, 800, 1600, 3200, 6400)
LLM_BUCKETS = (256, 1)


def _detect_lm_head_key(model_dir: Path) -> str:
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as st:
            if "thinker.lm_head.weight" in st.keys():
                return "thinker.lm_head.weight"
    return "thinker.model.embed_tokens.weight"


class Qwen3ASRCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str | None = None,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        encoder_buckets: Sequence[int] = ENCODER_BUCKETS,
        llm_buckets: Sequence[int] | None = None,
        context_length: int = 8192,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict | None = None,
        int8: bool | None = None,
        cache_hmfp: bool = True,
        forced_aligner: bool = False,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            model_name=model_name or Path(model_dir).name.lower().replace("-", "_").replace(".", "_"),
        )
        self.components = ALL_COMPONENTS if components is None else tuple(components)
        self.forced_aligner = bool(forced_aligner)
        self.encoder_buckets = tuple(int(b) for b in encoder_buckets)
        default_llm = (256,) if self.forced_aligner else LLM_BUCKETS
        self.llm_buckets = default_llm if llm_buckets is None else tuple(int(b) for b in llm_buckets)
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
            "encoder": tuple(BucketSpec(seq, {"seq_len": seq}) for seq in self.encoder_buckets),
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
            "forced_aligner": self.forced_aligner,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> Qwen3ASRCraftConfig:
        return Qwen3ASRCraftConfig.from_model_dir(self.model_dir)

    @cached_property
    def _lm_head_key(self) -> str:
        if self.forced_aligner:
            return "thinker.lm_head.weight"
        return _detect_lm_head_key(self.model_dir)

    @cached_property
    def _classify_num(self) -> int | None:
        if not self.forced_aligner:
            return None
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        return int(raw_cfg.get("thinker_config", {}).get("classify_num", 5000))

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def _graph_name(self, component: str, spec: BucketSpec) -> str:
        if component == "encoder":
            return format_graph_name(self.model_name, "encoder", str(spec.params["seq_len"]))
        if component == "llm":
            return format_graph_name(self.model_name, f"llm_{self.context_length}", str(spec.params["seq_len"]))
        raise KeyError(f"Unknown Qwen3-ASR Craft component: {component}")

    def _build_component_bucket(self, component: str, spec: BucketSpec) -> CraftGraphSpec:
        q = self._quant_opts[component]
        return build_qwen3_asr_graph(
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
            lm_head_key=self._lm_head_key,
            out_features=self._classify_num,
            all_logits=self.forced_aligner,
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
    llm_buckets: Sequence[int] | None = None,
    context_length: int = 8192,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
    cache_hmfp: bool = True,
    forced_aligner: bool = False,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = Qwen3ASRCraftPipeline(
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
        forced_aligner=forced_aligner,
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
