"""Native HiDream-O1-Image Dev Craft components, buckets, and build groups; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import HiDreamO1Config


COMPONENTS = ("text_prefill", "denoiser", "reference_text_prefill", "reference_denoiser", "vision")
DENOISER_COMPONENTS = ("text_prefill", "denoiser", "reference_text_prefill", "reference_denoiser")


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.hidream_o1_image.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=(
            "text_prefill",
            "denoiser",
            "reference_text_prefill",
            "reference_denoiser",
            "vision",
            "attention",
            "ffn",
        ),
    )
    base = 8 if int8 else 4
    denoiser_bits = overrides.get(
        "denoiser",
        overrides.get(
            "reference_denoiser",
            overrides.get("text_prefill", overrides.get("reference_text_prefill", base)),
        ),
    )
    vision_bits = overrides.get("vision", base)
    denoiser_opts = {
        "bits": denoiser_bits,
        "attention_bits": overrides.get("attention", denoiser_bits),
        "ffn_bits": overrides.get("ffn", denoiser_bits),
    }
    return {
        "text_prefill": dict(denoiser_opts),
        "denoiser": dict(denoiser_opts),
        "reference_text_prefill": dict(denoiser_opts),
        "reference_denoiser": dict(denoiser_opts),
        "vision": {
            "bits": vision_bits,
            "attention_bits": overrides.get("attention", vision_bits),
            "ffn_bits": overrides.get("ffn", vision_bits),
        },
    }


def build_component_specs(cfg: HiDreamO1Config) -> list[ComponentSpec]:
    max_image = max(cfg.image_token_buckets)
    max_ref = max(cfg.reference_image_token_buckets, key=lambda pair: pair[0] + pair[1])
    return [
        ComponentSpec(name="text_prefill", kind="craft", export_fn=None),
        ComponentSpec(
            name="denoiser",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=max_image),),
        ),
        ComponentSpec(name="reference_text_prefill", kind="craft", export_fn=None),
        ComponentSpec(
            name="reference_denoiser",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=max_ref[0]),),
        ),
        ComponentSpec(name="vision", kind="craft", export_fn=None),
    ]


def build_groups(
    cfg: HiDreamO1Config, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    max_image = max(cfg.image_token_buckets)
    max_ref = max(cfg.reference_image_token_buckets, key=lambda pair: pair[0] + pair[1])
    params = dict(
        text_sequence_length=cfg.text_sequence_length,
        reference_prefix_capacity=cfg.reference_prefix_capacity,
        image_token_buckets=(max_image,),
        reference_image_token_buckets=(max_ref,),
        max_patch_tokens=cfg.vision_patch_token_capacity,
        bits=8 if int8 else 4,
    )
    return [
        CraftBuildGroup(
            name="denoiser",
            components=DENOISER_COMPONENTS,
            export_fn=_export_bundle,
            params={
                **params,
                "components": DENOISER_COMPONENTS,
                "weight_options": {comp: weights[comp] for comp in DENOISER_COMPONENTS},
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="vision",
            components=("vision",),
            export_fn=_export_bundle,
            params={
                **params,
                "components": ("vision",),
                "weight_options": {"vision": weights["vision"]},
            },
            checkpoint_configs=("config.json",),
        ),
    ]
