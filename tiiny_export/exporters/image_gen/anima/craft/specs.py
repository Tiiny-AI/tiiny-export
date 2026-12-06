"""Native Anima components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import AnimaConfig, parse_size, transformer_token_count


def dynamic_image_capacity(cfg: AnimaConfig) -> int:
    """Single dynamic transformer capacity covering all advertised Anima resolutions."""
    return ceil_multiple(max(transformer_token_count(s) for s in cfg.transformer_input_sizes), 512)


def dynamic_bucket_key(cfg: AnimaConfig) -> str:
    return f"dynamic_{dynamic_image_capacity(cfg)}"


def dynamic_max_position_size(cfg: AnimaConfig) -> tuple[int, int]:
    """Return max (height, width) covering every advertised resolution."""
    return (
        max(parse_size(s)[1] for s in cfg.image_sizes),
        max(parse_size(s)[0] for s in cfg.image_sizes),
    )


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.anima.craft.export")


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


def build_component_specs(cfg: AnimaConfig) -> list[ComponentSpec]:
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
    cfg: AnimaConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    vae_tile_sizes = tuple((parse_size(size)[1], parse_size(size)[0]) for size in cfg.vae_tile_sizes)
    params = dict(
        context_length=cfg.context_length,
        input_sequence_length=cfg.input_sequence_length,
        image_token_capacities=(dynamic_image_capacity(cfg),),
        max_position_size=dynamic_max_position_size(cfg),
        vae_tile_sizes=vae_tile_sizes,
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
            checkpoint_configs=("text_encoder/config.json", "transformer/config.json"),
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
