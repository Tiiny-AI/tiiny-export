"""Native MiniMax H3 Image Craft components, buckets, and build groups; no SDK imports."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    DIT_COMPONENTS,
    NATIVE_CAPACITY,
    TEXT_COMPONENTS,
    MiniMaxH3ImageConfig,
    quantization_options,
    resolve_component_subdir,
)


ALL_CRAFT_COMPONENTS = (
    "vision_encoder",
    *TEXT_COMPONENTS,
    "image_projection",
    *DIT_COMPONENTS,
    "vae_encode",
    "vae_decode",
)

_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.minimax_h3_image.craft.export")


def build_component_specs(cfg: MiniMaxH3ImageConfig) -> list[ComponentSpec]:
    del cfg
    text_buckets = tuple(BucketSpec(key=str(length)) for length in NATIVE_CAPACITY.text)
    dit_buckets = tuple(BucketSpec(key=str(tokens)) for tokens in NATIVE_CAPACITY.dit)
    return [
        ComponentSpec(name="vision_encoder", kind="craft", export_fn=None),
        *(ComponentSpec(name=name, kind="craft", export_fn=None, buckets=text_buckets) for name in TEXT_COMPONENTS),
        ComponentSpec(
            name="image_projection",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=str(NATIVE_CAPACITY.projection_tile)),),
        ),
        *(ComponentSpec(name=name, kind="craft", export_fn=None, buckets=dit_buckets) for name in DIT_COMPONENTS),
        ComponentSpec(name="vae_encode", kind="craft", export_fn=None),
        ComponentSpec(name="vae_decode", kind="craft", export_fn=None),
        ComponentSpec(name="runtime", kind="runtime"),
    ]


def build_groups(
    cfg: MiniMaxH3ImageConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    tr_cfg = f"{resolve_component_subdir(cfg.model_dir, 'transformer')}/config.json"
    vae_cfg = f"{resolve_component_subdir(cfg.model_dir, 'vae')}/config.json"
    return [
        CraftBuildGroup(
            name="vision_encoder",
            components=("vision_encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("vision_encoder",),
                "weight_options": {"vision_encoder": weights["vision_encoder"]},
            },
            checkpoint_configs=("text_encoder/config.json",),
        ),
        *(
            CraftBuildGroup(
                name=comp,
                components=(comp,),
                export_fn=_export_bundle,
                params={
                    "components": (comp,),
                    "weight_options": {"text_encoder": weights["text_encoder"]},
                },
                checkpoint_configs=("text_encoder/config.json", tr_cfg),
            )
            for comp in TEXT_COMPONENTS
        ),
        CraftBuildGroup(
            name="image_projection",
            components=("image_projection",),
            export_fn=_export_bundle,
            params={
                "components": ("image_projection",),
                "weight_options": {"image_projection": weights["image_projection"]},
            },
            checkpoint_configs=(tr_cfg,),
        ),
        *(
            CraftBuildGroup(
                name=comp,
                components=(comp,),
                export_fn=_export_bundle,
                params={
                    "components": (comp,),
                    "weight_options": {"denoiser": weights["denoiser"]},
                },
                checkpoint_configs=(tr_cfg,),
            )
            for comp in DIT_COMPONENTS
        ),
        CraftBuildGroup(
            name="vae_encode",
            components=("vae_encode",),
            export_fn=_export_bundle,
            params={
                "components": ("vae_encode",),
                "weight_options": {"vae_encode": weights["vae_encode"]},
            },
            checkpoint_configs=(vae_cfg,),
        ),
        CraftBuildGroup(
            name="vae_decode",
            components=("vae_decode",),
            export_fn=_export_bundle,
            params={
                "components": ("vae_decode",),
                "weight_options": {"vae_decode": weights["vae_decode"]},
            },
            checkpoint_configs=(vae_cfg,),
        ),
    ]


__all__ = [
    "ALL_CRAFT_COMPONENTS",
    "DIT_COMPONENTS",
    "TEXT_COMPONENTS",
    "build_component_specs",
    "build_groups",
    "quantization_options",
]
