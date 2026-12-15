"""SDK-free component specs, CraftBuildGroups, and runtime asset helpers for CosyVoice3 RL."""

from __future__ import annotations

from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import (
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    CONTEXT_LENGTH,
    HIFT_WINDOW,
    MEL_BUCKETS,
    MODEL_TYPE,
    PREFILL_LENGTH,
)


ALL_COSYVOICE3_CRAFT_COMPONENTS: tuple[str, ...] = ("language", "flow", "hift")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.cosyvoice3.craft.export")


def _export_f0(*, model_dir: str, output_dir: str) -> str:
    from ..cpu_onnx import export_f0_predictor

    return export_f0_predictor(model_dir=model_dir, output_dir=output_dir)


def _export_conditioning(*, model_dir: str, output_dir: str) -> str:
    from ..cpu_onnx import export_conditioning

    return export_conditioning(model_dir=model_dir, output_dir=output_dir)


def _export_speaker_encoder(*, model_dir: str, output_dir: str) -> str:
    from ..cpu_onnx import export_speaker_encoder

    return export_speaker_encoder(model_dir=model_dir, output_dir=output_dir)


def _export_speech_tokenizer(*, model_dir: str, output_dir: str) -> str:
    from ..cpu_onnx import export_speech_tokenizer

    return export_speech_tokenizer(model_dir=model_dir, output_dir=output_dir)


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve CosyVoice3 RL per-component SSFP weights/activations (verified default: W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_COSYVOICE3_CRAFT_COMPONENTS,
        attention_components=("language", "flow"),
        default_weight_bits={"language": 8, "flow": 8, "hift": 8},
        default_act_bits={"language": 16, "flow": 8, "hift": 16},
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs() -> dict[str, tuple[BucketSpec, ...]]:
    """Return Craft bucket specs matching CosyVoice3 RL runtime topology."""
    return {
        "language": (
            BucketSpec(PREFILL_LENGTH, {"length": PREFILL_LENGTH}),
            BucketSpec(1, {"length": 1}),
        ),
        "flow": tuple(BucketSpec(n, {"frames": n}) for n in MEL_BUCKETS),
        "hift": (BucketSpec(HIFT_WINDOW, {"frames": HIFT_WINDOW}),),
    }


def build_component_specs() -> list[ComponentSpec]:
    """Declare CosyVoice3 RL Craft components while preserving CPU ONNX & runtime entries."""
    buckets = component_bucket_specs()
    return [
        *[
            ComponentSpec(
                name=name,
                kind="craft",
                export_fn=None,
                params={"capacity": CONTEXT_LENGTH} if name == "language" else {},
                buckets=buckets[name],
            )
            for name in ALL_COSYVOICE3_CRAFT_COMPONENTS
        ],
        ComponentSpec(
            name="f0_predictor",
            kind="cpu_onnx",
            export_fn=_export_f0,
        ),
        ComponentSpec(
            name="speaker_encoder",
            kind="cpu_onnx",
            export_fn=_export_speaker_encoder,
        ),
        ComponentSpec(
            name="speech_tokenizer",
            kind="cpu_onnx",
            export_fn=_export_speech_tokenizer,
        ),
        ComponentSpec(
            name="conditioning",
            kind="cpu_onnx",
            export_fn=_export_conditioning,
        ),
        *[
            ComponentSpec(name=name, kind="runtime")
            for name in (
                "rl_embeddings_and_tokenizer",
                "text_tokenization_and_prompting",
                "ras_sampling",
                "language_mask_rope_cache",
                "reference_audio_preprocessing",
                "flow_noise_and_conditioning",
                "f0_fp64_and_nsf",
                "source_stft_and_waveform_istft",
                "audio_scheduling_and_trimming",
            )
        ],
    ]


def export_runtime_assets(model_dir: str, output_dir: str) -> None:
    """Delegate runtime embedding/tokenizer/NSF export to ``assets``."""
    from ..assets import export_assets

    export_assets(model_dir, output_dir)


def build_groups(
    *,
    model_type: str = MODEL_TYPE,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations for CosyVoice3 RL."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "model_type": model_type,
                "components": (name,),
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("CosyVoice-BlankEN/config.json",),
        )
        for name in ALL_COSYVOICE3_CRAFT_COMPONENTS
    ]


__all__ = [
    "ALL_COSYVOICE3_CRAFT_COMPONENTS",
    "build_component_specs",
    "build_groups",
    "component_bucket_specs",
    "export_runtime_assets",
    "quantization_options",
]
