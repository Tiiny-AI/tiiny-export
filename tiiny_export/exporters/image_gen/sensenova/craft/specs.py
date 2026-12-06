"""Native SenseNova Craft components, buckets, and build groups; no SDK imports."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_weight_groups
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, make_craft_bundle_exporter

from ..specs import (
    SenseNovaExportConfig,
    build_image_embedder_spec,
    build_pixel_head_spec,
)


def dynamic_image_capacity(cfg: SenseNovaExportConfig) -> int:
    """Single dynamic MoT image capacity covering all advertised SenseNova resolutions."""
    buckets = cfg.image_llm_buckets if cfg.use_pixel_head else cfg.image_token_buckets
    return ceil_multiple(max(buckets), 512)


NPU_COMPONENTS = ("text_prefill", "text_decode", "image_condition_prefill", "image_llm_core", "denoiser")


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.image_gen.sensenova.craft.export")


def quantization_options(*, int8: bool = False, quant_groups: dict | None = None) -> dict[str, dict[str, int]]:
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=(*NPU_COMPONENTS, "unified_model", "attention", "ffn"),
    )
    base = overrides.get("unified_model", 8 if int8 else 4)
    result = {}
    for component in NPU_COMPONENTS:
        bits = overrides.get(component, base)
        result[component] = {
            "bits": bits,
            "attention_bits": overrides.get("attention", bits),
            "ffn_bits": overrides.get("ffn", bits),
        }
    return result


def build_component_specs(cfg: SenseNovaExportConfig, *, int8: bool = False) -> list[ComponentSpec]:
    specs = [
        ComponentSpec(name="text_prefill", kind="craft", export_fn=None),
        ComponentSpec(name="text_decode", kind="craft", export_fn=None),
        build_image_embedder_spec(vision_branch="generation", name="image_embedder"),
        build_image_embedder_spec(vision_branch="reference", name="image_condition_embedder"),
        ComponentSpec(name="image_condition_prefill", kind="craft", export_fn=None),
    ]
    if cfg.use_pixel_head:
        specs.extend(
            [
                ComponentSpec(
                    name="image_llm_core",
                    kind="craft",
                    export_fn=None,
                    buckets=(BucketSpec(key=dynamic_image_capacity(cfg)),),
                ),
                build_pixel_head_spec(cfg, int8=int8),
            ]
        )
    else:
        specs.append(
            ComponentSpec(
                name="denoiser",
                kind="craft",
                export_fn=None,
                buckets=(BucketSpec(key=dynamic_image_capacity(cfg)),),
            )
        )
    return specs


def build_groups(
    cfg: SenseNovaExportConfig, *, int8: bool = False, quant_groups: dict | None = None
) -> list[CraftBuildGroup]:
    weights = quantization_options(int8=int8, quant_groups=quant_groups)
    target = "image_llm_core" if cfg.use_pixel_head else "denoiser"
    components = ("text_prefill", "text_decode", "image_condition_prefill", target)
    image_buckets = (dynamic_image_capacity(cfg),)
    condition_len = cfg.reference_max_pixels // (cfg.patch_size * cfg.merge_size) ** 2
    return [
        CraftBuildGroup(
            name="unified_model",
            components=components,
            export_fn=_export_bundle,
            params={
                "components": components,
                "text_sequence_length": cfg.text_sequence_length,
                "condition_sequence_length": condition_len,
                "cache_capacity": cfg.cache_capacity,
                "max_image_tokens": cfg.max_image_tokens,
                "image_buckets": image_buckets,
                "use_pixel_head": cfg.use_pixel_head,
                "bits": 8 if int8 else 4,
                "weight_options": {comp: weights[comp] for comp in components},
            },
            checkpoint_configs=("config.json",),
        )
    ]
