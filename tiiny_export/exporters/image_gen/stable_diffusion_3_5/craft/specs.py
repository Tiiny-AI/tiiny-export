"""Native SD3.5 Craft components, buckets, and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import SD35Config, parse_size, transformer_token_count


def dynamic_image_capacity(cfg: SD35Config) -> int:
    """Single dynamic transformer capacity covering all advertised SD3.5 resolutions."""
    return ceil_multiple(max(transformer_token_count(s) for s in cfg.transformer_input_sizes), 512)


def dynamic_bucket_key(cfg: SD35Config) -> str:
    return f"dynamic_{dynamic_image_capacity(cfg)}"


_export_bundle = make_craft_bundle_exporter(
    "tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.export"
)


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=("clip_l", "clip_g", "t5", "transformer", "vae", "attention", "ffn"),
    )
    base = 8 if int8 else 4
    result = {}
    for component in ("clip_l", "clip_g", "t5", "transformer", "vae"):
        bits = overrides.get(component, base)
        result[component] = {"bits": bits}
        if component != "vae":
            result[component].update(
                attention_bits=overrides.get("attention", bits),
                ffn_bits=overrides.get("ffn", bits),
            )
    return result


def build_component_specs(cfg: SD35Config) -> list[ComponentSpec]:
    return [
        ComponentSpec(name="clip_l", kind="craft", export_fn=None),
        ComponentSpec(name="clip_g", kind="craft", export_fn=None),
        ComponentSpec(name="t5", kind="craft", export_fn=None),
        ComponentSpec(
            name="transformer",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=dynamic_bucket_key(cfg)),),
        ),
        ComponentSpec(
            name="vae",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.vae_tile_sizes),
        ),
    ]


def build_groups(
    cfg: SD35Config, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="clip_l",
            components=("clip_l",),
            export_fn=_export_bundle,
            params={
                "components": ("clip_l",),
                "clip_sequence_length": cfg.clip_sequence_length,
                "weight_options": {"clip_l": weights["clip_l"]},
            },
            checkpoint_configs=("text_encoder/config.json",),
        ),
        CraftBuildGroup(
            name="clip_g",
            components=("clip_g",),
            export_fn=_export_bundle,
            params={
                "components": ("clip_g",),
                "clip_sequence_length": cfg.clip_sequence_length,
                "weight_options": {"clip_g": weights["clip_g"]},
            },
            checkpoint_configs=("text_encoder_2/config.json",),
        ),
        CraftBuildGroup(
            name="t5",
            components=("t5",),
            export_fn=_export_bundle,
            params={
                "components": ("t5",),
                "t5_sequence_length": cfg.t5_sequence_length,
                "weight_options": {"t5": weights["t5"]},
            },
            checkpoint_configs=("text_encoder_3/config.json",),
        ),
        CraftBuildGroup(
            name="transformer",
            components=("transformer",),
            export_fn=_export_bundle,
            params={
                "components": ("transformer",),
                "clip_sequence_length": cfg.clip_sequence_length,
                "t5_sequence_length": cfg.t5_sequence_length,
                "image_token_capacities": (dynamic_image_capacity(cfg),),
                "weight_options": {"transformer": weights["transformer"]},
            },
            checkpoint_configs=("transformer/config.json",),
        ),
        CraftBuildGroup(
            name="vae",
            components=("vae",),
            export_fn=_export_bundle,
            params={
                "components": ("vae",),
                "vae_tile_sizes": tuple((parse_size(s)[1], parse_size(s)[0]) for s in cfg.vae_tile_sizes),
                "weight_options": {"vae": weights["vae"]},
            },
            checkpoint_configs=("vae/config.json",),
        ),
    ]
