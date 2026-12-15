"""SDK-free component specs, CraftBuildGroups, and decoder metadata writer for Realtime."""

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
from tiiny_export.exporters.tts.vibevoice.craft.config import compute_codec_state_shapes

from ..specs import DIFFUSION_STEPS, REPLAY_WINDOW, TEXT_WINDOW
from .config import VibeVoiceRealtimeCraftConfig


ALL_REALTIME_COMPONENTS: tuple[str, ...] = (
    "text_model",
    "tts_model",
    "diffusion_sampler",
    "acoustic_connector",
    "acoustic_decoder",
)
REALTIME_RUNTIME_COMPONENTS: tuple[str, ...] = (
    "text_tokenization",
    "voice_cache_initialization",
    "text_speech_window_scheduling",
    "diffusion_noise_sampling",
    "speech_latent_scaling",
    "streaming_audio_output",
)
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.vibevoice.realtime.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Realtime per-component SSFP weights/activations (verified default: W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_REALTIME_COMPONENTS,
        attention_components=("text_model", "tts_model"),
        default_weight_bits=8,
        default_act_bits=16,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs(
    *,
    language_lengths: tuple[int, ...] = (TEXT_WINDOW, 1),
    diffusion_steps: int = DIFFUSION_STEPS,
) -> dict[str, tuple[BucketSpec, ...]]:
    """Return canonical Craft bucket specs for VibeVoice-Realtime NPU components."""
    return {
        "text_model": tuple(BucketSpec(key=n, params={"length": n}) for n in language_lengths),
        "tts_model": (
            *(BucketSpec(key=n, params={"length": n}) for n in language_lengths),
            BucketSpec(key=REPLAY_WINDOW, params={"length": REPLAY_WINDOW}),
            BucketSpec(key="cfg2", params={"mode": "cfg2"}),
        ),
        "diffusion_sampler": (BucketSpec(key=diffusion_steps, params={"steps": diffusion_steps}),),
        "acoustic_connector": (BucketSpec(key=1, params={"length": 1}),),
        "acoustic_decoder": (BucketSpec(key=1, params={"length": 1}),),
    }


def write_decoder_metadata(model_dir: str | Path, output_dir: str | Path) -> Path:
    """Compute and write ``metadata/acoustic_decoder.json`` state_shapes without tracing."""
    cfg = VibeVoiceRealtimeCraftConfig.from_model_dir(model_dir)
    path = Path(output_dir).resolve() / "metadata" / "acoustic_decoder.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"state_shapes": compute_codec_state_shapes(cfg.acoustic_decoder)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def build_component_specs(
    work_dir: str | Path,
    *,
    language_lengths: tuple[int, ...] = (TEXT_WINDOW, 1),
    diffusion_steps: int = DIFFUSION_STEPS,
) -> list[ComponentSpec]:
    """Declare VibeVoice-Realtime NPU Craft components alongside unchanged runtime stages."""
    del work_dir
    buckets = component_bucket_specs(language_lengths=language_lengths, diffusion_steps=diffusion_steps)
    specs = [
        ComponentSpec(
            name=name,
            kind="craft",
            export_fn=None,
            buckets=buckets[name],
        )
        for name in ALL_REALTIME_COMPONENTS
    ]
    return specs + [ComponentSpec(name=name, kind="runtime") for name in REALTIME_RUNTIME_COMPONENTS]


def build_groups(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations for VibeVoice-Realtime's five NPU components."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "components": (name,),
                "model_name": "VibeVoice-Realtime-0.5B",
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        )
        for name in ALL_REALTIME_COMPONENTS
    ]


__all__ = [
    "ALL_REALTIME_COMPONENTS",
    "REALTIME_RUNTIME_COMPONENTS",
    "build_component_specs",
    "build_groups",
    "component_bucket_specs",
    "quantization_options",
    "write_decoder_metadata",
]
