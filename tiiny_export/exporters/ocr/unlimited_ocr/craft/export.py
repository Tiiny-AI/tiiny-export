"""Unlimited-OCR Craft pipeline for the DeepSeek-V2 MoE text_encoder component."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import save_file

from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    CraftWeightResolver,
    LookupAsset,
    TextCraftPipeline,
    default_llm_build_options,
    run_pipeline_debug_cli,
    token_embedding_asset,
)

from ..specs import ROPE_PARAMETERS_ASSET
from .text_encoder import UnlimitedOCRPrecision, UnlimitedOCRTextConfig, UnlimitedOCRTextGraph


if TYPE_CHECKING:
    import tiiny_ir as tir


def build_rope_runtime_parameters(config: UnlimitedOCRTextConfig) -> dict[str, torch.Tensor]:
    """Build runtime RoPE parameters matching Unlimited-OCR's rope_parameters.safetensors contract."""
    dim = config.head_dim
    indices = torch.arange(0, dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (config.rope_theta ** (indices / dim))
    return {
        "inv_freq": inv_freq.contiguous(),
        "position_scale": torch.tensor(1.0, dtype=torch.float32),
        "attention_scale": torch.tensor(1.0, dtype=torch.float32),
    }


class UnlimitedOCRCraftPipeline(TextCraftPipeline):
    """Declare Unlimited-OCR MoE text_encoder buckets, token embedding, and RoPE parameter asset."""

    component_name: str = "text_encoder"

    @cached_property
    def config(self) -> UnlimitedOCRTextConfig:
        cfg = UnlimitedOCRTextConfig.from_model_dir(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def precision(self) -> UnlimitedOCRPrecision:
        return UnlimitedOCRPrecision.from_quant(
            int8=self.int8,
            quant_groups=self.quant_groups,
            cache_hmfp=self.cache_hmfp,
        )

    def compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            loop_layout=None,
        )

    def build_graph_for_length(self, sequence_length: int) -> CraftGraphSpec:
        built = UnlimitedOCRTextGraph(
            self.config,
            sequence_length=sequence_length,
            context_length=self.context_length,
            precision=self.precision,
        ).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name=self.graph_name(sequence_length),
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=self.compile_options(),
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="model.embed_tokens.weight",
        )

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        assets = super().materialize_assets(weight_group, resolver, bundle_root)
        if weight_group == self.component_name:
            rope_path = bundle_root / ROPE_PARAMETERS_ASSET
            save_file(build_rope_runtime_parameters(self.config), str(rope_path))
            assets.setdefault(self.component_name, {})[ROPE_PARAMETERS_ASSET] = ROPE_PARAMETERS_ASSET
        return assets


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    components: tuple[str, ...] = ("text_encoder",),
    image_sizes: tuple[int, ...] = (1024, 640),
    context_length: int = 3072,
    input_sequence_lengths: tuple[int, ...] = (256, 1),
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
) -> Any:
    """Build and materialize Unlimited-OCR Craft bundles (vision or text_encoder)."""
    requested = tuple(components)
    if set(requested) <= {"sam_encoder", "clip_projector"}:
        from tiiny_export.exporters.ocr.unlimited_svg.craft.export import (
            export_craft_bundle as export_vision_craft_bundle,
        )

        return export_vision_craft_bundle(
            model_dir=model_dir,
            model_name=model_name,
            output_dir=output_dir,
            cache_dir=cache_dir,
            image_sizes=image_sizes,
            components=requested,
            int8=int8,
            quant_groups=quant_groups,
            debug_dir=debug_dir,
        )
    pipeline = UnlimitedOCRCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> Any:
    return run_pipeline_debug_cli(UnlimitedOCRCraftPipeline, argv=argv, context_length=3072)


if __name__ == "__main__":
    main()
