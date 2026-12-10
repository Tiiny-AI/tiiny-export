"""Build device configuration from the shared pipeline's artifact registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    inspect_kv_cache_precision,
    relpath_or_same,
    required_hmm,
)

from .specs import (
    DIT_COMPONENTS,
    MODEL_TYPE,
    NATIVE_CAPACITY,
    TEXT_CHUNK_TOKENS,
    TEXT_COMPONENTS,
    MiniMaxH3ImageConfig,
    dit_layer_ranges,
    image_token_count,
    quantization_options,
    text_layer_ranges,
)


def _recorded_weight_options(
    registry: ArtifactRegistry,
    component: str,
    option_key: str,
    fallback: dict[str, int],
) -> dict[str, int]:
    meta = registry.get_craft_component(component) or {}
    recorded = (meta.get("request") or {}).get("weight_options") or {}
    if isinstance(recorded, dict) and isinstance(recorded.get(option_key), dict):
        return recorded[option_key]
    return fallback


class MiniMaxH3ImageConfigBuilder:
    def __init__(self, cfg: MiniMaxH3ImageConfig, *, output_dir: str | None = None) -> None:
        self._cfg = cfg
        self._output_dir = output_dir

    def _path(self, path: str) -> str:
        return relpath_or_same(path, self._output_dir)

    def build(
        self,
        *,
        artifact_registry: ArtifactRegistry,
        int8: bool = False,
        quant_groups: dict | None = None,
    ) -> dict[str, Any]:
        cfg = self._cfg
        root = Path(self._output_dir or ".")
        vae = json.loads((root / "vae_config.json").read_text())
        sampling = json.loads((root / "pdd_config.json").read_text())
        if sampling["num_inference_steps"] != 6 or len(sampling["sigmas"]) != 7:
            raise ValueError("MiniMax H3 Image requires its six-step PDD schedule")
        artifacts: dict[str, dict[str, str]] = {}
        compile_options: dict[str, dict] = {}
        text_lengths = NATIVE_CAPACITY.text
        dit_lengths = NATIVE_CAPACITY.dit
        condition_tokens = text_lengths[-1]
        reference_tokens = NATIVE_CAPACITY.max_reference_latent_tokens
        max_references = NATIVE_CAPACITY.max_reference_images

        component_keys: list[tuple[str, list[Any]]] = [
            ("vision_encoder", ["__default__"]),
            *((name, [str(length) for length in text_lengths]) for name in TEXT_COMPONENTS),
            ("image_projection", [str(NATIVE_CAPACITY.projection_tile)]),
            *((name, [str(tokens) for tokens in dit_lengths]) for name in DIT_COMPONENTS),
            ("vae_encode", ["__default__"]),
            ("vae_decode", ["__default__"]),
        ]
        for component, keys in component_keys:
            paths: dict[str, str] = {}
            for key in keys:
                rel = required_hmm(artifact_registry, component, key, root)
                runtime_key: Any = key
                if component.startswith("vae_"):
                    runtime_key = cfg.vae_tile_size
                elif component == "vision_encoder":
                    runtime_key = NATIVE_CAPACITY.vision_patches
                paths[str(runtime_key)] = rel
            artifacts[component] = paths
            compile_options[component] = {}

        profiles = []
        for size in cfg.image_sizes:
            width, height = map(int, size.split(":"))
            count = image_token_count(width, height)
            capacity = count
            t2i_joint = cfg.text_tokens + capacity
            edit_joint = condition_tokens + max_references * reference_tokens + capacity
            t2i_dit = next((tokens for tokens in dit_lengths if tokens >= t2i_joint), None)
            edit_dit = next((tokens for tokens in dit_lengths if tokens >= edit_joint), None)
            if t2i_dit is None or edit_dit is None:
                raise ValueError(f"No DiT token bucket covers {t2i_joint}/{edit_joint} packed tokens")
            profiles.append(
                dict(
                    width=width,
                    height=height,
                    image_tokens=count,
                    image_token_capacity=capacity,
                    t2i_joint_sequence_length=t2i_joint,
                    t2i_dit_packed_length=t2i_dit,
                    edit_joint_sequence_length=edit_joint,
                    edit_dit_packed_length=edit_dit,
                )
            )

        fallback_weights = quantization_options(int8=int8, quant_groups=quant_groups)
        te_weights = _recorded_weight_options(
            artifact_registry, "text_encoder", "text_encoder", fallback_weights["text_encoder"]
        )
        proj_weights = _recorded_weight_options(
            artifact_registry, "image_projection", "image_projection", fallback_weights["image_projection"]
        )
        den_weights = _recorded_weight_options(
            artifact_registry, "denoiser", "denoiser", fallback_weights["denoiser"]
        )
        vae_weights = _recorded_weight_options(
            artifact_registry, "vae_decode", "vae_decode", fallback_weights["vae_decode"]
        )
        vis_weights = _recorded_weight_options(
            artifact_registry, "vision_encoder", "vision_encoder", fallback_weights["vision_encoder"]
        )
        if not dynamic_component_keys(artifact_registry, "vision_encoder", root, port_name="active_patches"):
            raise RuntimeError("Component 'vision_encoder' must expose dynamic 'active_patches' port")
        for component in DIT_COMPONENTS:
            if not dynamic_component_keys(artifact_registry, component, root):
                raise RuntimeError(f"Component {component!r} must expose dynamic 'active_tokens' port")
        vision_execution = "dynamic_prefix_v1"
        return dict(
            schema_version=8,
            model_type=MODEL_TYPE,
            supported_tasks=["t2i", "edit"],
            width=1024,
            height=1024,
            image_sizes=list(cfg.image_sizes),
            profiles=profiles,
            tokenizer="tokenizer",
            token_embedding="token_embedding.safetensors",
            text_config="text_config.json",
            text_encoder=dict(
                sequence_lengths=list(text_lengths),
                hidden_size=5120,
                num_layers=50,
                refiner_layers=2,
                feature_boundary="pre_final_norm",
                prompt_tokens=NATIVE_CAPACITY.max_prompt_tokens,
                execution="layer_major_chunked_prefill_v1",
                cache_precision=inspect_kv_cache_precision(
                    artifact_registry, TEXT_COMPONENTS, [str(c) for c in text_lengths], root
                ),
                chunk_tokens=TEXT_CHUNK_TOKENS,
                num_key_value_heads=8,
                head_dim=128,
                parts=[
                    dict(component=component, layer_range=list(bounds))
                    for component, bounds in zip(TEXT_COMPONENTS, text_layer_ranges(), strict=True)
                ],
            ),
            dit=dict(
                hidden_size=5376,
                head_dim=128,
                rope_freq_dim=16,
                rope_theta=10000,
                token_order={
                    "t2i": ["text", "image"],
                    "edit": ["vision_condition", "text_condition", "reference", "image"],
                },
                token_lengths=list(dit_lengths),
                pdd_heads=6,
                residual_scale=1024,
                max_image_tokens=NATIVE_CAPACITY.max_target_tokens,
                num_layers=50,
                parts=[
                    dict(component=component, layer_range=list(bounds))
                    for component, bounds in zip(DIT_COMPONENTS, dit_layer_ranges(), strict=True)
                ],
            ),
            vae=dict(
                layout="tiled_host",
                latent_channels=24,
                compression_ratio=16,
                window_size=cfg.vae_tile_size,
                min_overlap=cfg.vae_min_overlap,
                latents_mean=vae["latents_mean"],
                latents_std=vae["latents_std"],
                pixel_mean=[0.485, 0.456, 0.406],
                pixel_std=[0.229, 0.224, 0.225],
            ),
            sampling=dict(steps=6, sigmas=sampling["sigmas"]),
            reference=dict(
                max_images=max_references,
                resize_long_edge=NATIVE_CAPACITY.max_reference_edge,
                size_multiple=32,
                vision_patch_tokens=NATIVE_CAPACITY.vision_patches,
                vision_condition_tokens=NATIVE_CAPACITY.max_reference_vision_tokens + 2,
                condition_tokens=condition_tokens,
                latent_tokens=reference_tokens,
                timestep=cfg.reference_timestep,
                execution=vision_execution,
            ),
            execution=dict(mode="dynamic_prefix_v1", projection_tile=NATIVE_CAPACITY.projection_tile),
            artifacts=artifacts,
            weight_manifests={
                name: self._path(package["index"]) for name, package in artifact_registry.get_weight_packages().items()
            },
            compile=compile_options,
            precision={
                "text_encoder": te_weights["bits"],
                "text_refiner": te_weights["refiner_bits"],
                "image_projection": proj_weights["bits"],
                "denoiser": den_weights["bits"],
                "denoiser_sensitive": den_weights["sensitive_bits"],
                "vae": vae_weights["bits"],
                "vision_encoder": vis_weights["bits"],
            },
            model_config="model_config.json",
            processor="processor",
        )


def build_config(
    cfg: MiniMaxH3ImageConfig,
    registry: ArtifactRegistry,
    output_dir: str,
    *,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> dict[str, Any]:
    return MiniMaxH3ImageConfigBuilder(cfg, output_dir=output_dir).build(
        artifact_registry=registry,
        int8=int8,
        quant_groups=quant_groups,
    )
