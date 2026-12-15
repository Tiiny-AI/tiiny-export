"""SDK-free component specs, CraftBuildGroups, and streaming metadata writers for VibeVoice-1.5B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import (
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    DIFFUSION_STEPS,
    LANGUAGE_PREFILL_LENGTHS,
    NPU_COMPONENTS,
    PACKAGE_NAME,
    RUNTIME_COMPONENTS,
    has_convolution_state,
)
from .config import VibeVoiceCraftConfig, compute_codec_state_shapes


ALL_VIBEVOICE_COMPONENTS: tuple[str, ...] = NPU_COMPONENTS
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.vibevoice.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve VibeVoice per-component SSFP weights/activations (verified default: W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_VIBEVOICE_COMPONENTS,
        attention_components=("language_model",),
        default_weight_bits=8,
        default_act_bits=16,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs(
    *,
    language_lengths: tuple[int, ...] = (*reversed(LANGUAGE_PREFILL_LENGTHS), 1),
    diffusion_steps: int = DIFFUSION_STEPS,
) -> dict[str, tuple[BucketSpec, ...]]:
    """Return canonical Craft bucket specs for VibeVoice-1.5B NPU components."""
    return {
        "language_model": (
            *(BucketSpec(key=n, params={"length": n}) for n in language_lengths),
            BucketSpec(key="cfg2", params={"mode": "cfg2"}),
        ),
        "diffusion_sampler": (BucketSpec(key=diffusion_steps, params={"steps": diffusion_steps}),),
        "acoustic_connector": (BucketSpec(key=1),),
        "acoustic_tokenizer.encoder": (BucketSpec(key=1),),
        "speech_feedback": (BucketSpec(key=1),),
        "acoustic_tokenizer.decoder": (BucketSpec(key=1),),
    }


def write_codec_metadata(model_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Compute and write ``metadata/<component>.json`` state_shapes without compiling or tracing."""
    cfg = VibeVoiceCraftConfig.from_model_dir(model_dir)
    meta_dir = Path(output_dir).resolve() / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    mapping = (
        ("acoustic_tokenizer.encoder", cfg.acoustic_encoder),
        ("acoustic_tokenizer.decoder", cfg.acoustic_decoder),
        ("speech_feedback", cfg.semantic_encoder),
    )
    written: list[Path] = []
    for name, codec_cfg in mapping:
        path = meta_dir / f"{name}.json"
        path.write_text(
            json.dumps({"state_shapes": compute_codec_state_shapes(codec_cfg)}, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


def build_component_specs(
    work_dir: str | Path,
    *,
    language_lengths: tuple[int, ...] = (*reversed(LANGUAGE_PREFILL_LENGTHS), 1),
    diffusion_steps: int = DIFFUSION_STEPS,
) -> list[ComponentSpec]:
    """Declare VibeVoice-1.5B NPU Craft components alongside unchanged runtime stages."""
    del work_dir
    buckets = component_bucket_specs(language_lengths=language_lengths, diffusion_steps=diffusion_steps)
    specs = [
        ComponentSpec(
            name=name,
            kind="craft",
            export_fn=None,
            buckets=buckets[name],
        )
        for name in ALL_VIBEVOICE_COMPONENTS
    ]
    runtime_specs = [ComponentSpec(name=name, kind="runtime") for name in RUNTIME_COMPONENTS]
    return [*specs, *runtime_specs]


def build_groups(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations matching VibeVoice-1.5B's six NPU components."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "components": (name,),
                "model_name": PACKAGE_NAME,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        )
        for name in ALL_VIBEVOICE_COMPONENTS
    ]


__all__ = [
    "ALL_VIBEVOICE_COMPONENTS",
    "build_component_specs",
    "build_groups",
    "component_bucket_specs",
    "has_convolution_state",
    "quantization_options",
    "write_codec_metadata",
]
