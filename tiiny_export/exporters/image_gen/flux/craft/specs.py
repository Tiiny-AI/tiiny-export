"""Native Flux.2 components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import FluxConfig, max_latent_extent, parse_size


def dynamic_image_capacity(cfg: FluxConfig) -> int:
    """Single dynamic transformer capacity covering all advertised resolutions and reference budgets."""
    return ceil_multiple(max(cfg.transformer_token_buckets), 512)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.flux.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then text/transformer attention/FFN weight overrides."""
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=("text_encoder", "transformer", "vae", "vae_encoder", "attention", "ffn"),
    )
    base = 8 if int8 else 4
    result = {}
    for component in ("text_encoder", "transformer", "vae", "vae_encoder"):
        fallback = overrides.get("vae", base) if component == "vae_encoder" else base
        bits = overrides.get(component, fallback)
        result[component] = {"bits": bits}
        if component in ("text_encoder", "transformer"):
            result[component].update(
                attention_bits=overrides.get("attention", bits),
                ffn_bits=overrides.get("ffn", bits),
            )
    return result


def build_component_specs(cfg: FluxConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(name="text_encoder", kind="craft", export_fn=None),
        ComponentSpec(
            name="transformer",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=dynamic_image_capacity(cfg)),),
        ),
        ComponentSpec(
            name="vae",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.vae_decoder_tile_sizes),
        ),
        ComponentSpec(
            name="vae_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.vae_encoder_tile_sizes),
        ),
    ]


def build_groups(
    cfg: FluxConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("text_encoder",),
                "context_length": cfg.context_length,
                "weight_options": {"text_encoder": weights["text_encoder"]},
            },
            checkpoint_configs=("text_encoder/config.json",),
        ),
        CraftBuildGroup(
            name="transformer",
            components=("transformer",),
            export_fn=_export_bundle,
            params={
                "components": ("transformer",),
                "context_length": cfg.context_length,
                "token_buckets": (dynamic_image_capacity(cfg),),
                "rope_extent": max_latent_extent(cfg),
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
                "vae_decoder_tile_sizes": tuple(
                    (parse_size(s)[1], parse_size(s)[0]) for s in cfg.vae_decoder_tile_sizes
                ),
                "weight_options": {"vae": weights["vae"]},
            },
            checkpoint_configs=("vae/config.json",),
        ),
        CraftBuildGroup(
            name="vae_encoder",
            components=("vae_encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("vae_encoder",),
                "vae_encoder_tile_sizes": tuple(
                    (parse_size(s)[1], parse_size(s)[0]) for s in cfg.vae_encoder_tile_sizes
                ),
                "weight_options": {"vae_encoder": weights["vae_encoder"]},
            },
            checkpoint_configs=("vae/config.json",),
        ),
    ]
