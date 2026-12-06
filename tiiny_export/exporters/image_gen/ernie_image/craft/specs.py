"""Native ERNIE Image components, buckets and materialization stages; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import ErnieImageConfig, _parse_size, max_position_size_for_bucket


def dynamic_image_capacity(cfg: ErnieImageConfig) -> int:
    """Single dynamic image token capacity covering all configured ERNIE Image resolutions."""
    token_stride = cfg.vae_scale_factor * cfg.transformer_patch_size
    max_tokens = 0
    for size in (*cfg.image_sizes, *cfg.transformer_input_sizes):
        width, height = _parse_size(size)
        if width % token_stride or height % token_stride:
            raise ValueError(f"Transformer image size {size} must be divisible by {token_stride}")
        max_tokens = max(max_tokens, (width // token_stride) * (height // token_stride))
    return ceil_multiple(max_tokens, 512)


def max_dynamic_position_size(cfg: ErnieImageConfig) -> tuple[int, int]:
    max_h = max(_parse_size(size)[1] for size in (*cfg.image_sizes, *cfg.transformer_input_sizes))
    max_w = max(_parse_size(size)[0] for size in (*cfg.image_sizes, *cfg.transformer_input_sizes))
    for bucket in cfg.transformer_input_sizes:
        bw, bh = max_position_size_for_bucket(cfg, bucket)
        max_h = max(max_h, bh)
        max_w = max(max_w, bw)
    return max_h, max_w


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.ernie_image.craft.export")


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


def build_component_specs(cfg: ErnieImageConfig) -> list[ComponentSpec]:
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
    cfg: ErnieImageConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    capacity = dynamic_image_capacity(cfg)
    max_pos = max_dynamic_position_size(cfg)
    vae_tile_sizes = tuple((_parse_size(size)[1], _parse_size(size)[0]) for size in cfg.vae_tile_sizes)
    params = dict(
        context_length=cfg.context_length,
        input_sequence_length=cfg.input_sequence_length,
        image_token_capacities=(capacity,),
        max_position_size=max_pos,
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
