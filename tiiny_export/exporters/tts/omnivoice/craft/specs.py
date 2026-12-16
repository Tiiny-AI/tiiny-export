"""SDK-free component and CraftBuildGroup specifications for OmniVoice Craft export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import (
    AssetSpec,
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    CODEC_HEAD_FRAMES,
    CODEC_TAIL_LENGTHS,
    DENOISER_LENGTHS,
    RUNTIME_FILES,
    build_reference_audio_encoder_spec,
)


ALL_OMNIVOICE_COMPONENTS: tuple[str, ...] = ("denoiser", "codec_head", "codec_tail")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.omnivoice.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve OmniVoice SSFP weights/activations (verified default: denoiser W8A8+head A16, codec W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_OMNIVOICE_COMPONENTS,
        attention_components=("denoiser",),
        default_weight_bits={"denoiser": 8, "codec_head": 8, "codec_tail": 8},
        default_act_bits={"denoiser": 8, "codec_head": 16, "codec_tail": 16},
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs() -> dict[str, tuple[BucketSpec, ...]]:
    """Return the canonical Craft bucket specs for OmniVoice NPU components."""
    return {
        "denoiser": tuple(BucketSpec(n, {"sequence_length": n}) for n in DENOISER_LENGTHS),
        "codec_head": tuple(BucketSpec(n, {"frames": n}) for n in CODEC_HEAD_FRAMES),
        "codec_tail": tuple(BucketSpec(n, {"length": n}) for n in CODEC_TAIL_LENGTHS),
    }


def build_component_specs(model_dir: str, asset_dir: str) -> list[ComponentSpec]:
    """Declare OmniVoice NPU Craft components alongside unchanged runtime assets."""
    source = Path(model_dir).resolve()
    assets_root = Path(asset_dir).resolve()
    buckets = component_bucket_specs()
    return [
        ComponentSpec(
            name="denoiser",
            kind="craft",
            export_fn=None,
            buckets=buckets["denoiser"],
        ),
        ComponentSpec(
            name="codec_head",
            kind="craft",
            export_fn=None,
            buckets=buckets["codec_head"],
        ),
        ComponentSpec(
            name="codec_tail",
            kind="craft",
            export_fn=None,
            buckets=buckets["codec_tail"],
        ),
        ComponentSpec(
            name="text_and_sampling",
            kind="runtime",
            assets=tuple(AssetSpec(str(assets_root / name), name, required=True) for name in RUNTIME_FILES)
            + tuple(
                AssetSpec(str(source / name), f"tokenizer/{name}", required=True)
                for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
            ),
        ),
        build_reference_audio_encoder_spec(model_dir),
    ]


def build_groups(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations matching OmniVoice's three runtime weight manifests."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    group_defs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("denoiser", ("config.json",)),
        ("codec_head", ("config.json", "audio_tokenizer/config.json")),
        ("codec_tail", ("config.json", "audio_tokenizer/config.json")),
    )
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "components": (name,),
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=ckpts,
        )
        for name, ckpts in group_defs
    ]
