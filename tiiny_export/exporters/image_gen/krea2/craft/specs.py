"""Native Krea 2 components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    Krea2Config,
    dynamic_bucket_key,
    dynamic_image_capacity,
    max_latent_extent,
    parse_size,
)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.krea2.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then text/transformer attention/FFN weight overrides."""
    overrides = resolve_weight_groups(quant_groups, allowed=("text_encoder", "transformer", "vae", "attention", "ffn"))
    base = 8 if int8 else 4
    result = {}
    for component in ("text_encoder", "transformer", "vae"):
        bits = overrides.get(component, base)
        result[component] = {"bits": bits}
        if component != "vae":
            result[component].update(
                attention_bits=overrides.get("attention", bits),
                ffn_bits=overrides.get("ffn", bits),
            )
    return result


def build_component_specs(cfg: Krea2Config) -> list[ComponentSpec]:
    return [
        ComponentSpec(name="text_encoder", kind="craft", export_fn=None),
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
    cfg: Krea2Config, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    rope_max_h, rope_max_w = max_latent_extent(cfg)
    params = dict(
        context_length=cfg.context_length,
        select_layers=cfg.text_encoder_select_layers,
        image_token_capacities=(dynamic_image_capacity(cfg),),
        rope_extent=(rope_max_h, rope_max_w),
        vae_tile_sizes=tuple((parse_size(size)[1], parse_size(size)[0]) for size in cfg.vae_tile_sizes),
    )
    return [
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=_export_bundle,
            params={
                **params,
                "components": ("text_encoder",),
                "weight_options": {"text_encoder": weights["text_encoder"]},
            },
            checkpoint_configs=("text_encoder/config.json",),
        ),
        CraftBuildGroup(
            name="transformer",
            components=("transformer",),
            export_fn=_export_bundle,
            params={
                **params,
                "components": ("transformer",),
                "weight_options": {"transformer": weights["transformer"]},
            },
            checkpoint_configs=("transformer/config.json",),
        ),
        CraftBuildGroup(
            name="vae",
            components=("vae",),
            export_fn=_export_bundle,
            params={
                **params,
                "components": ("vae",),
                "weight_options": {"vae": weights["vae"]},
            },
            checkpoint_configs=("vae/config.json",),
        ),
    ]
