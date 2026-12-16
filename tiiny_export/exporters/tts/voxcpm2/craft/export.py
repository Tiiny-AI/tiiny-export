"""Native Craft export pipeline for VoxCPM2."""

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

from ..specs import MODELS, VoxCPM2Config
from .config import VoxCPM2CraftConfig
from .graph import (
    build_audio_vae_decoder,
    build_audio_vae_encoder,
    build_base_lm,
    build_dit,
    build_feat_encoder,
    build_residual_lm,
)
from .specs import ALL_VOXCPM2_COMPONENTS, component_bucket_specs, quantization_options
from .weights import VoxCPM2VAEWeightResolver


__all__ = [
    "VoxCPM2CraftPipeline",
    "export_craft_bundle",
]


class VoxCPM2CraftPipeline(CraftExportPipeline):
    """Declare and compile native Craft graphs for VoxCPM2."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "voxcpm2",
        components: tuple[str, ...] | list[str] | None = None,
        buckets: tuple[str | int, ...] | list[str | int] | None = None,
        context_length: int | None = None,
        input_sequence_lengths: tuple[int, ...] | list[int] | None = None,
        feat_encoder_sequence_lengths: tuple[int, ...] | list[int] | None = None,
        audio_vae_encoder_patch_chunk_size: int | None = None,
        audio_vae_latent_chunk_size: int | None = None,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        int8: bool | None = None,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        base = MODELS["voxcpm2"]
        self.cfg = VoxCPM2Config(
            model_dir=str(self.model_dir),
            context_length=base.context_length if context_length is None else int(context_length),
            input_sequence_lengths=(
                base.input_sequence_lengths
                if input_sequence_lengths is None
                else tuple(int(v) for v in input_sequence_lengths)
            ),
            lm_names=base.lm_names,
            llm_layers=base.llm_layers,
            embeddings=base.embeddings,
            audio_vae_latent_chunk_size=(
                base.audio_vae_latent_chunk_size
                if audio_vae_latent_chunk_size is None
                else int(audio_vae_latent_chunk_size)
            ),
            audio_vae_encoder_patch_chunk_size=(
                base.audio_vae_encoder_patch_chunk_size
                if audio_vae_encoder_patch_chunk_size is None
                else int(audio_vae_encoder_patch_chunk_size)
            ),
            feat_encoder_layers=base.feat_encoder_layers,
            feat_encoder_sequence_lengths=(
                base.feat_encoder_sequence_lengths
                if feat_encoder_sequence_lengths is None
                else tuple(int(v) for v in feat_encoder_sequence_lengths)
            ),
            dit_layers=base.dit_layers,
            audio_vae_encoder_layers=base.audio_vae_encoder_layers,
            audio_vae_decoder_layers=base.audio_vae_decoder_layers,
        )
        selected = ALL_VOXCPM2_COMPONENTS if components is None else tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(ALL_VOXCPM2_COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {ALL_VOXCPM2_COMPONENTS}")
        self.components = selected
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
            "components": list(self.components),
            "context_length": self.cfg.context_length,
            "input_sequence_lengths": list(self.cfg.input_sequence_lengths),
            "feat_encoder_sequence_lengths": list(self.cfg.feat_encoder_sequence_lengths),
            "audio_vae_encoder_patch_chunk_size": self.cfg.audio_vae_encoder_patch_chunk_size,
            "audio_vae_latent_chunk_size": self.cfg.audio_vae_latent_chunk_size,
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
        }
        if self._bucket_filter is not None:
            kwargs["buckets"] = list(self._bucket_filter)
        return kwargs

    @cached_property
    def craft_config(self) -> VoxCPM2CraftConfig:
        return VoxCPM2CraftConfig.from_model_dir(self.model_dir)

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        if weight_group in ("audio_vae_encoder", "audio_vae_decoder"):
            return VoxCPM2VAEWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)
        return CraftWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "text_llm_base_lm" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "minicpm_base_lm", f"{self.cfg.context_length}_{int(spec.params['seq_len'])}"
                    ),
                    build=lambda s=spec: build_base_lm(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["text_llm_base_lm"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["text_llm_base_lm"]
            )
        if "text_llm_residual_lm" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name,
                        "minicpm_residual_lm",
                        f"{self.cfg.context_length}_{int(spec.params['seq_len'])}",
                    ),
                    build=lambda s=spec: build_residual_lm(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["text_llm_residual_lm"],
                        cache_hmfp=self.cache_hmfp,
                    ),
                )
                for spec in self._component_buckets["text_llm_residual_lm"]
            )
        if "feat_encoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "feat_encoder", str(int(spec.params["input_sequence_length"]))
                    ),
                    build=lambda s=spec: build_feat_encoder(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["feat_encoder"],
                    ),
                )
                for spec in self._component_buckets["feat_encoder"]
            )
        if "dit" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(self.model_name, "dit_10step"),
                    build=lambda s=spec: build_dit(
                        model_name=self.model_name,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["dit"],
                    ),
                )
                for spec in self._component_buckets["dit"]
            )
        if "audio_vae_encoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "audiovae_encoder", str(self.cfg.audio_vae_encoder_patch_chunk_size)
                    ),
                    build=lambda s=spec: build_audio_vae_encoder(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["audio_vae_encoder"],
                    ),
                )
                for spec in self._component_buckets["audio_vae_encoder"]
            )
        if "audio_vae_decoder" in self.components:
            entries.extend(
                GraphEntry(
                    name=format_graph_name(
                        self.model_name, "audiovae_decoder", str(self.cfg.audio_vae_latent_chunk_size)
                    ),
                    build=lambda s=spec: build_audio_vae_decoder(
                        model_name=self.model_name,
                        cfg=self.cfg,
                        craft_cfg=self.craft_config,
                        spec=s,
                        quant_bits=self._quant_opts["audio_vae_decoder"],
                    ),
                )
                for spec in self._component_buckets["audio_vae_decoder"]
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
    context_length: int | None = None,
    input_sequence_lengths: tuple[int, ...] | list[int] | None = None,
    feat_encoder_sequence_lengths: tuple[int, ...] | list[int] | None = None,
    audio_vae_encoder_patch_chunk_size: int | None = None,
    audio_vae_latent_chunk_size: int | None = None,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    int8: bool | None = None,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    """Build and materialize a VoxCPM2 CraftBundle for BaseComponentPipelineExporter."""
    pipeline = VoxCPM2CraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        buckets=buckets,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        feat_encoder_sequence_lengths=feat_encoder_sequence_lengths,
        audio_vae_encoder_patch_chunk_size=audio_vae_encoder_patch_chunk_size,
        audio_vae_latent_chunk_size=audio_vae_latent_chunk_size,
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
