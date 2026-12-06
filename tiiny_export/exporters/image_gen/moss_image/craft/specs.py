"""Native MOSS Image components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import MOSSImageConfig, parse_size


def dynamic_joint_length(cfg: MOSSImageConfig) -> int:
    """Single dynamic joint sequence capacity covering all configured MOSS Image resolutions."""
    return ceil_multiple(max(cfg.joint_lengths), 1024)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.moss_image.craft.export")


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


def build_component_specs(cfg: MOSSImageConfig) -> list[ComponentSpec]:
    joint_cap = dynamic_joint_length(cfg)
    return [
        ComponentSpec(
            name="text_encoder",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=str(cfg.text_prefill_length)),),
        ),
        ComponentSpec(
            name="transformer",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=str(joint_cap)),),
        ),
        ComponentSpec(
            name="transformer_uncond",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=str(joint_cap)),),
        ),
        ComponentSpec(
            name="vae",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.vae_tile_sizes),
        ),
    ]


def build_groups(
    cfg: MOSSImageConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    rope_max_h = max(parse_size(size)[1] // 16 for size in cfg.image_sizes)
    rope_max_w = max(parse_size(size)[0] // 16 for size in cfg.image_sizes)
    vae_tile_sizes = tuple((parse_size(size)[1], parse_size(size)[0]) for size in cfg.vae_tile_sizes)
    joint_cap = dynamic_joint_length(cfg)
    params = dict(
        text_length=cfg.text_prefill_length,
        max_text_length=cfg.max_text_sequence_length,
        joint_lengths=(joint_cap,),
        rope_extent=(rope_max_h, rope_max_w),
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
            components=("transformer", "transformer_uncond"),
            export_fn=_export_bundle,
            params={
                **params,
                "components": ("transformer", "transformer_uncond"),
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
