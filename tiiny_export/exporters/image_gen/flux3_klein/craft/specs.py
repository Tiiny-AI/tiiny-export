"""Native FLUX 3 Image Klein Craft components, buckets, and build groups; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import Flux3Config, capacity_config, parse_size


TRANSFORMER_COMPONENTS = (
    "transformer_image_stream",
    "transformer_reference_stream",
    "transformer_text_stream",
    "transformer_joint",
    "transformer_output",
)

ALL_CRAFT_COMPONENTS = (
    "text_encoder",
    *TRANSFORMER_COMPONENTS,
    "vae_decoder",
    "vae_encoder",
)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.flux3_klein.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then text/transformer attention/FFN weight overrides."""
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=(
            "text_encoder",
            "transformer",
            *TRANSFORMER_COMPONENTS,
            "vae",
            "vae_decoder",
            "vae_encoder",
            "attention",
            "ffn",
        ),
    )
    base = 8 if int8 else 4
    result: dict[str, dict[str, int]] = {}
    te_bits = overrides.get("text_encoder", base)
    result["text_encoder"] = {
        "bits": te_bits,
        "attention_bits": overrides.get("attention", te_bits),
        "ffn_bits": overrides.get("ffn", te_bits),
    }
    tr_base = overrides.get("transformer", base)
    for comp in TRANSFORMER_COMPONENTS:
        bits = overrides.get(comp, tr_base)
        if comp == "transformer_output":
            result[comp] = {"bits": bits}
        else:
            result[comp] = {
                "bits": bits,
                "attention_bits": overrides.get("attention", bits),
                "ffn_bits": overrides.get("ffn", bits),
            }
    vae_base = overrides.get("vae", base)
    result["vae_decoder"] = {"bits": overrides.get("vae_decoder", vae_base)}
    result["vae_encoder"] = {"bits": overrides.get("vae_encoder", vae_base)}
    return result


def build_component_specs(cfg: Flux3Config) -> list[ComponentSpec]:
    cfg = capacity_config(cfg)
    return [
        ComponentSpec(name="text_encoder", kind="craft", export_fn=None),
        ComponentSpec(
            name="transformer_image_stream",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=tokens) for tokens in cfg.image_stream_tokens),
        ),
        ComponentSpec(
            name="transformer_reference_stream",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=tokens) for tokens in cfg.reference_stream_tokens),
        ),
        ComponentSpec(
            name="transformer_text_stream",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=tokens) for tokens in cfg.text_stream_tokens),
        ),
        ComponentSpec(
            name="transformer_joint",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=tokens) for tokens in cfg.joint_tokens),
        ),
        ComponentSpec(
            name="transformer_output",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=tokens) for tokens in cfg.output_tokens),
        ),
        ComponentSpec(
            name="vae_decoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.decoder_sizes),
        ),
        ComponentSpec(
            name="vae_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=size) for size in cfg.encoder_sizes),
        ),
        ComponentSpec(name="runtime", kind="runtime"),
    ]


def build_groups(cfg: Flux3Config, *, int8: bool = False, quant_groups: dict | None = None) -> list[CraftBuildGroup]:
    cfg = capacity_config(cfg)
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    decoder_tiles = tuple((parse_size(size)[1], parse_size(size)[0]) for size in cfg.decoder_sizes)
    encoder_tiles = tuple((parse_size(size)[1], parse_size(size)[0]) for size in cfg.encoder_sizes)
    common_params = dict(
        text_tokens=cfg.text_tokens,
        residual_scale=cfg.residual_scale,
        image_stream_tokens=cfg.image_stream_tokens,
        reference_stream_tokens=cfg.reference_stream_tokens,
        text_stream_tokens=cfg.text_stream_tokens,
        joint_tokens=cfg.joint_tokens,
        output_tokens=cfg.output_tokens,
        vae_decoder_tile_sizes=decoder_tiles,
        vae_encoder_tile_sizes=encoder_tiles,
    )
    return [
        CraftBuildGroup(
            name="text_encoder",
            components=("text_encoder",),
            export_fn=_export_bundle,
            params={
                **common_params,
                "components": ("text_encoder",),
                "weight_options": {"text_encoder": weights["text_encoder"]},
            },
            checkpoint_configs=("config.json", "text_encoder/config.json"),
        ),
        CraftBuildGroup(
            name="transformer",
            components=TRANSFORMER_COMPONENTS,
            export_fn=_export_bundle,
            params={
                **common_params,
                "components": TRANSFORMER_COMPONENTS,
                "weight_options": {comp: weights[comp] for comp in TRANSFORMER_COMPONENTS},
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="vae_decoder",
            components=("vae_decoder",),
            export_fn=_export_bundle,
            params={
                **common_params,
                "components": ("vae_decoder",),
                "weight_options": {"vae_decoder": weights["vae_decoder"]},
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="vae_encoder",
            components=("vae_encoder",),
            export_fn=_export_bundle,
            params={
                **common_params,
                "components": ("vae_encoder",),
                "weight_options": {"vae_encoder": weights["vae_encoder"]},
            },
            checkpoint_configs=("config.json",),
        ),
    ]
