"""SDK-free shared declarations and config helpers for Craft single-bucket dynamic ViTs."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from tiiny_export.exporters.common.component_spec import (
    ArtifactRegistry,
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple


def default_qwen_dynamic_window(patch_capacity: int) -> int:
    """Return a 32-aligned dynamic loop tile dividing ``patch_capacity``."""
    if patch_capacity % 512 == 0:
        return 512
    if patch_capacity % 768 == 0:
        return 768
    return 256


def qwen_capacity_and_window(
    *,
    image_sizes: tuple[str, ...],
    patch_size: int = 16,
    merge_size: int = 2,
    bucket_visual_tokens: tuple[int, ...] | None = None,
) -> tuple[int, int, int]:
    """Return ``(max_patch_tokens, patch_capacity, window)`` for a Qwen-family ViT config."""
    if bucket_visual_tokens:
        max_patch_tokens = max(int(tokens) for tokens in bucket_visual_tokens) * (merge_size**2)
    else:
        max_patch_tokens = max(
            (int(h) // patch_size) * (int(w) // patch_size)
            for size in image_sizes
            for w, h in [size.split(":")]
        )
    patch_capacity = ceil_multiple(max_patch_tokens, 256)
    return max_patch_tokens, patch_capacity, default_qwen_dynamic_window(patch_capacity)


def dynamic_vision_component_spec() -> ComponentSpec:
    """Declare a single-bucket dynamic Craft ``vision_encoder`` component."""
    return ComponentSpec(
        name="vision_encoder",
        kind="craft",
        export_fn=None,
        buckets=(BucketSpec(key="dynamic"),),
    )


def dynamic_vision_build_group(*, export_fn: Callable, params: dict[str, Any]) -> CraftBuildGroup:
    """Declare the Craft build group for a single-bucket dynamic ``vision_encoder``."""
    return CraftBuildGroup(
        name="vision_encoder",
        components=("vision_encoder",),
        export_fn=export_fn,
        params=params,
        checkpoint_configs=("config.json",),
    )


def build_qwen_vision_group(
    *,
    image_sizes: tuple[str, ...],
    export_fn: Callable,
    patch_size: int = 16,
    merge_size: int = 2,
    bucket_visual_tokens: tuple[int, ...] | None = None,
    expected_num_layers: int | None = None,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> CraftBuildGroup:
    """Build the Qwen dynamic ViT ``CraftBuildGroup`` without importing SDK modules."""
    _, patch_capacity, window = qwen_capacity_and_window(
        image_sizes=image_sizes,
        patch_size=patch_size,
        merge_size=merge_size,
        bucket_visual_tokens=bucket_visual_tokens,
    )
    return dynamic_vision_build_group(
        export_fn=export_fn,
        params={
            "patch_capacity": patch_capacity,
            "window": window,
            "expected_num_layers": expected_num_layers,
            "int8": int8,
            "quant_groups": quant_groups,
        },
    )


def _relpath(output_dir: str, path: str) -> str:
    return os.path.relpath(path, output_dir) if os.path.isabs(path) else path


def require_craft_vision_artifacts(
    document: dict[str, Any],
    *,
    artifact_registry: ArtifactRegistry,
    output_dir: str,
) -> tuple[str, str]:
    """Verify Craft ``vision_encoder`` bundle artifacts exist and return relative ``(hmm, ports)``."""
    weight_manifests = document.get("weight_manifests")
    if (
        not isinstance(weight_manifests, dict)
        or "vision_encoder" not in weight_manifests
        or artifact_registry.get_craft_component("vision_encoder") is None
    ):
        raise RuntimeError("Missing materialized Craft vision_encoder component")
    vision_hmm = artifact_registry.get_hmm("vision_encoder", "dynamic")
    if not vision_hmm:
        raise RuntimeError("Missing required HMM artifact for vision_encoder['dynamic']")
    vision_ports = artifact_registry.get_craft_port("vision_encoder", "dynamic")
    if not vision_ports:
        raise RuntimeError("Missing Craft vision_encoder['dynamic'] port metadata")
    return _relpath(output_dir, vision_hmm), _relpath(output_dir, vision_ports)


def apply_dynamic_vision_config(
    document: dict[str, Any],
    *,
    artifact_registry: ArtifactRegistry,
    output_dir: str,
    family: str,
    patch_capacity: int,
    window: int,
    max_patch_tokens: int,
    max_image_tokens: int,
    extra_model: dict[str, Any] | None = None,
    extra_dynamic: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach unified Craft dynamic ViT metadata to a VLM / VLM-embedding config dict."""
    rel_hmm, rel_ports = require_craft_vision_artifacts(
        document, artifact_registry=artifact_registry, output_dir=output_dir
    )
    dynamic_info: dict[str, Any] = {
        "enabled": True,
        "family": family,
        "patch_capacity": patch_capacity,
        "window": window,
        "max_patch_tokens": max_patch_tokens,
        "max_image_tokens": max_image_tokens,
        "hmm_vision_path": rel_hmm,
        "ports_path": rel_ports,
    }
    if extra_dynamic:
        dynamic_info.update(extra_dynamic)
    model_entry: dict[str, Any] = {
        "dynamic": True,
        "family": family,
        "hmm_vision_path": rel_hmm,
        "ports_path": rel_ports,
        "patch_capacity": patch_capacity,
        "window": window,
        "max_patch_tokens": max_patch_tokens,
        "max_image_tokens": max_image_tokens,
    }
    if extra_model:
        model_entry.update(extra_model)
    document["vision_ports_path"] = rel_ports
    document["dynamic_vision"] = dynamic_info
    document["models"] = [model_entry]
    return document


def apply_gemma4_dynamic_vision_config(
    document: dict[str, Any],
    *,
    artifact_registry: ArtifactRegistry,
    output_dir: str,
    architecture: str,
    patch_capacity: int,
    output_capacity: int,
    patch_size: int,
    pooling_kernel_size: int,
    max_soft_tokens: int,
    window: int | None = None,
) -> dict[str, Any]:
    """Attach unified Craft dynamic ViT metadata to a Gemma4 / Gemma4-E config dict."""
    rel_hmm, rel_ports = require_craft_vision_artifacts(
        document, artifact_registry=artifact_registry, output_dir=output_dir
    )
    resolved_window = (
        window
        if window is not None
        else (patch_capacity if architecture == "unified" else default_qwen_dynamic_window(patch_capacity))
    )
    document["vision_ports_path"] = rel_ports
    document["dynamic_vision"] = {
        "enabled": True,
        "family": f"gemma4_{architecture}",
        "architecture": architecture,
        "patch_capacity": patch_capacity,
        "output_capacity": output_capacity,
        "window": resolved_window,
        "hmm_vision_path": rel_hmm,
        "ports_path": rel_ports,
    }
    document["vision"] = {
        "dynamic": True,
        "architecture": architecture,
        "hmm_path": rel_hmm,
        "ports_path": rel_ports,
        "patch_capacity": patch_capacity,
        "output_capacity": output_capacity,
        "window": resolved_window,
        "patch_size": patch_size,
        "pooling_kernel_size": pooling_kernel_size,
        "max_soft_tokens": max_soft_tokens,
    }
    return document
