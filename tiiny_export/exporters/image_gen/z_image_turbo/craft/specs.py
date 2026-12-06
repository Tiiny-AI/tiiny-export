"""Native Turbo components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import ZImageTurboConfig, max_latent_extent, parse_size, transformer_token_count


def dynamic_image_capacity(cfg: ZImageTurboConfig) -> int:
    """Single dynamic image token capacity covering all configured Z-Image resolutions."""
    max_tokens = max(transformer_token_count(size) for size in (*cfg.image_sizes, *cfg.transformer_input_sizes))
    return ceil_multiple(max_tokens, 512)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.z_image_turbo.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then transformer attention/FFN weight overrides."""
    overrides = resolve_weight_groups(quant_groups, allowed=("text_encoder", "transformer", "vae", "attention", "ffn"))
    # Weight overrides never change the fixed 8-bit attention computation.
    base = 8 if int8 else 4
    result = {}
    for component in ("text_encoder", "transformer", "vae"):
        bits = overrides.get(component, base)
        result[component] = {"bits": bits}
        if component != "vae":
            result[component].update(
                attention_bits=overrides.get("attention", bits), ffn_bits=overrides.get("ffn", bits)
            )
    return result


def build_component_specs(cfg: ZImageTurboConfig) -> list[ComponentSpec]:
    capacity = dynamic_image_capacity(cfg)
    return [
        ComponentSpec(name="text_encoder", kind="craft", export_fn=None),
        ComponentSpec(
            name="transformer",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=f"dynamic_{capacity}"),),
        ),
        ComponentSpec(
            name="vae",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.vae_tile_sizes),
        ),
    ]


def build_groups(
    cfg: ZImageTurboConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    if len(cfg.vae_tile_sizes) != 1:
        raise ValueError("Z-Image Craft currently supports one VAE tile profile")
    width, height = parse_size(cfg.vae_tile_sizes[0])
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    capacity = dynamic_image_capacity(cfg)
    rope_max_h, rope_max_w = max_latent_extent(cfg)
    params = dict(
        context_length=cfg.context_length,
        image_token_capacities=(capacity,),
        rope_extent=(max(96, rope_max_h), max(96, rope_max_w)),
        vae_tile_size=(height, width),
        apply_fp16_weight_scaling=not cfg.distilled,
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
            params={**params, "components": ("vae",), "weight_options": {"vae": weights["vae"]}},
            checkpoint_configs=("vae/config.json",),
        ),
    ]
