"""Native Craft export pipeline for Qwen3-TTS."""

from __future__ import annotations

from dataclasses import replace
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

from ..specs import MODELS, Qwen3TTSConfig
from .config import Qwen3TTSCraftConfig
from .graph import (
    build_codec_predictor,
    build_talker,
    build_tokenizer_decoder,
    build_tokenizer_decoder_postprocessor,
    build_tokenizer_encoder,
)
from .specs import (
    component_bucket_specs,
    craft_components_for_config,
    quantization_options,
)
from .weights import Qwen3TTSTalkerWeightResolver, Qwen3TTSTokenizerWeightResolver


__all__ = [
    "Qwen3TTSCraftPipeline",
    "export_craft_bundle",
]


class Qwen3TTSCraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs across all five Qwen3-TTS variants."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str | None = None,
        model_type: str = "qwen3_tts_0.6b_base",
        tokenizer_dir: str | Path | None = None,
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        context_length: int | None = None,
        input_sequence_lengths: tuple[int, ...] | list[int] | None = None,
        tokenizer_input_code_lengths: tuple[int, ...] | list[int] | None = None,
        tokenizer_encoder_context_length: int | None = None,
        tokenizer_postprocessor_input_sequence_length: int | None = None,
        tokenizer_decoder_cache_capacity: int = 2048,
        tokenizer_encoder_sequence_length: int = 256,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        del model_name
        base = MODELS[model_type]
        super().__init__(model_dir=model_dir, model_name=model_type)
        self.model_type = model_type
        self.tokenizer_dir = (
            Path(tokenizer_dir).resolve()
            if tokenizer_dir is not None
            else (self.model_dir / "speech_tokenizer").resolve()
        )
        self.cfg: Qwen3TTSConfig = replace(
            base,
            model_dir=str(self.model_dir),
            context_length=base.context_length if context_length is None else int(context_length),
            input_sequence_lengths=(
                base.input_sequence_lengths
                if input_sequence_lengths is None
                else tuple(int(v) for v in input_sequence_lengths)
            ),
            tokenizer_input_code_lengths=(
                base.tokenizer_input_code_lengths
                if tokenizer_input_code_lengths is None
                else tuple(int(v) for v in tokenizer_input_code_lengths)
            ),
            tokenizer_encoder_context_length=(
                base.tokenizer_encoder_context_length
                if tokenizer_encoder_context_length is None
                else int(tokenizer_encoder_context_length)
            ),
            tokenizer_postprocessor_input_sequence_length=(
                base.tokenizer_postprocessor_input_sequence_length
                if tokenizer_postprocessor_input_sequence_length is None
                else int(tokenizer_postprocessor_input_sequence_length)
            ),
        )
        allowed = craft_components_for_config(self.cfg)
        selected = allowed if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
            raise ValueError(f"components must be a nonempty unique subset of {allowed}")
        self.components = selected
        self.tokenizer_decoder_cache_capacity = int(tokenizer_decoder_cache_capacity)
        self.tokenizer_encoder_sequence_length = int(tokenizer_encoder_sequence_length)
        self.weight_bits = weight_bits if weight_bits is not None else (None if int8 is None else (8 if int8 else 4))
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

        all_buckets = component_bucket_specs(self.cfg)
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
            "model_type": self.model_type,
            "tokenizer_dir": str(self.tokenizer_dir),
            "components": list(self.components),
            "context_length": self.cfg.context_length,
            "input_sequence_lengths": list(self.cfg.input_sequence_lengths),
            "tokenizer_input_code_lengths": list(self.cfg.tokenizer_input_code_lengths),
            "tokenizer_encoder_context_length": self.cfg.tokenizer_encoder_context_length,
            "tokenizer_postprocessor_input_sequence_length": self.cfg.tokenizer_postprocessor_input_sequence_length,
            "tokenizer_decoder_cache_capacity": self.tokenizer_decoder_cache_capacity,
            "tokenizer_encoder_sequence_length": self.tokenizer_encoder_sequence_length,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> Qwen3TTSCraftConfig:
        return Qwen3TTSCraftConfig.from_model_dir(self.model_dir, self.tokenizer_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        talker_q = self._quant_opts["talker"]
        if (
            weight_group == "talker"
            and talker_q["attention_bits"] == 8
            and talker_q["ffn_bits"] == 8
            and talker_q["head_bits"] == 8
        ):
            return Qwen3TTSTalkerWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)
        if weight_group in ("tokenizer_decoder", "tokenizer_decoder_postprocessor"):
            return Qwen3TTSTokenizerWeightResolver(self.tokenizer_dir, registry, cache_dir=params_cache_dir)
        if weight_group == "tokenizer_encoder":
            return CraftWeightResolver(self.tokenizer_dir, registry, cache_dir=params_cache_dir)
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "talker" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "talker",
                        f"{self.cfg.context_length}_{int(spec.params['input_sequence_length'])}",
                    ),
                    build=lambda s=spec: build_talker(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["talker"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["talker"]
            )
        if "codec_predictor" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "codec_predictor"),
                    build=lambda s=spec: build_codec_predictor(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["codec_predictor"],
                    ),
                )
                for spec in self._component_buckets["codec_predictor"]
            )
        if "tokenizer_decoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "tokenizer_decoder_streaming",
                        str(int(spec.params["input_sequence_length"])),
                    ),
                    build=lambda s=spec: build_tokenizer_decoder(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        cache_capacity=self.tokenizer_decoder_cache_capacity,
                        quant_bits=self._quant_opts["tokenizer_decoder"],
                    ),
                )
                for spec in self._component_buckets["tokenizer_decoder"]
            )
        if "tokenizer_encoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "tokenizer_encoder",
                        f"{self.cfg.tokenizer_encoder_context_length}_{self.tokenizer_encoder_sequence_length}",
                    ),
                    build=lambda: build_tokenizer_encoder(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        sequence_length=self.tokenizer_encoder_sequence_length,
                        quant_bits=self._quant_opts["tokenizer_encoder"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for _spec in self._component_buckets["tokenizer_encoder"]
            )
        if "tokenizer_decoder_postprocessor" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "tokenizer_decoder_postprocessor",
                        str(int(spec.params["input_sequence_length"])),
                    ),
                    build=lambda s=spec: build_tokenizer_decoder_postprocessor(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["tokenizer_decoder_postprocessor"],
                    ),
                )
                for spec in self._component_buckets["tokenizer_decoder_postprocessor"]
            )
        return entries


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str = "qwen3_tts_0.6b_base",
    model_type: str | None = None,
    tokenizer_dir: str | None = None,
    output_dir: str,
    components: tuple[str, ...] | list[str] | None = None,
    buckets: tuple[str | int, ...] | list[str | int] | None = None,
    context_length: int | None = None,
    input_sequence_lengths: tuple[int, ...] | list[int] | None = None,
    tokenizer_input_code_lengths: tuple[int, ...] | list[int] | None = None,
    tokenizer_encoder_context_length: int | None = None,
    tokenizer_postprocessor_input_sequence_length: int | None = None,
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
    """Compile Qwen3-TTS Craft components into external HMIR + HMM + weight artifacts."""
    del jobs
    variant = model_name if model_type is None else model_type
    return Qwen3TTSCraftPipeline(
        model_dir=model_dir,
        model_type=variant,
        tokenizer_dir=tokenizer_dir,
        components=components,
        buckets=buckets,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        tokenizer_input_code_lengths=tokenizer_input_code_lengths,
        tokenizer_encoder_context_length=tokenizer_encoder_context_length,
        tokenizer_postprocessor_input_sequence_length=tokenizer_postprocessor_input_sequence_length,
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
