"""Native component topology and shared-weight build stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import DIT_PREFIX_CAPACITY, QwenImage21Config, dynamic_target_capacity


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.qwenimage21.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then transformer attention/FFN weight overrides."""
    overrides = resolve_weight_groups(
        quant_groups, allowed=("text_encoder", "vision", "transformer", "vae", "attention", "ffn")
    )
    # Weight overrides never change the fixed 8-bit attention computation.
    base = 8 if int8 else 4
    result = {}
    for component in ("text_encoder", "vision", "transformer", "vae"):
        bits = overrides.get(component, base)
        result[component] = {"bits": bits}
        if component != "vae":
            result[component].update(
                attention_bits=overrides.get("attention", bits), ffn_bits=overrides.get("ffn", bits)
            )
    return result


def build_component_specs(cfg: QwenImage21Config) -> list[ComponentSpec]:
    return [
        ComponentSpec(name="text_encoder", kind="craft", export_fn=None),
        ComponentSpec(
            name="vision",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=f"{w}x{h}") for h, w in cfg.vision_grids),
        ),
        ComponentSpec(
            name="transformer_prefix_text",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=cfg.input_sequence_length),),
        ),
        ComponentSpec(
            name="transformer_prefix_image",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=max(h * w for h, w in cfg.vision_grids)),),
        ),
        ComponentSpec(
            name="transformer_target_image",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=dynamic_target_capacity(cfg)),),
        ),
        ComponentSpec(name="vae_decoder", kind="craft", export_fn=None),
        ComponentSpec(name="vae_encoder", kind="craft", export_fn=None),
        ComponentSpec(name="runtime", kind="runtime"),
    ]


def build_groups(
    cfg: QwenImage21Config, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    params = dict(
        text_length=cfg.input_sequence_length,
        text_cache_capacity=cfg.max_sequence_length,
        prefix_capacity=DIT_PREFIX_CAPACITY,
        prefix_image_tokens=max(h * w for h, w in cfg.vision_grids),
        target_tokens=(dynamic_target_capacity(cfg),),
        vision_grids=cfg.vision_grids,
        vae_tile=(cfg.vae_tile_size, cfg.vae_tile_size),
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
            name="vision",
            components=("vision",),
            export_fn=_export_bundle,
            params={**params, "components": ("vision",), "weight_options": {"vision": weights["vision"]}},
            checkpoint_configs=("text_encoder/config.json", "transformer/config.json"),
        ),
        CraftBuildGroup(
            name="transformer",
            components=("transformer_prefix_text", "transformer_prefix_image", "transformer_target_image"),
            export_fn=_export_bundle,
            params={
                **params,
                "components": (
                    "transformer_prefix_text",
                    "transformer_prefix_image",
                    "transformer_target_image",
                ),
                "weight_options": {"transformer": weights["transformer"]},
            },
            checkpoint_configs=("transformer/config.json",),
        ),
        CraftBuildGroup(
            name="vae_decoder",
            components=("vae_decoder",),
            export_fn=_export_bundle,
            params={**params, "components": ("vae_decoder",), "weight_options": {"vae": weights["vae"]}},
            checkpoint_configs=("vae/config.json", "transformer/config.json"),
        ),
        CraftBuildGroup(
            name="vae_encoder",
            components=("vae_encoder",),
            export_fn=_export_bundle,
            params={**params, "components": ("vae_encoder",), "weight_options": {"vae": weights["vae"]}},
            checkpoint_configs=("vae/config.json", "transformer/config.json"),
        ),
    ]
