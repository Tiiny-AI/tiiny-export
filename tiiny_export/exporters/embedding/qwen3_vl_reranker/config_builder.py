"""Runtime config builder for Qwen3-VL Reranker."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import (
    apply_dynamic_vision_config,
    qwen_capacity_and_window,
)

from .specs import Qwen3VLRerankerConfig


class Qwen3VLRerankerConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: Qwen3VLRerankerConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir
        self._create_time = create_time

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 1:
            raise RuntimeError(
                f"Qwen3-VL Reranker config requires one input sequence length, got {self._cfg.input_sequence_lengths!r}"
            )

        input_sequence_length = self._cfg.input_sequence_lengths[0]
        if len(self._cfg.image_sizes) != len(self._cfg.vision_bucket_visual_tokens):
            raise ValueError("Each vision bucket must define one visual-token capacity")

        document: dict[str, Any] = {
            "model_name": self._model_name,
            "create_time": self._create_time,
            "spatial_merge_size": self._cfg.vision_spatial_merge_size,
            "context_length": self._cfg.context_length,
            "vision_bucket_type": "visual_token_capacity",
            "vision_max_pixels": self._cfg.vision_max_pixels,
            "vision_max_visual_tokens": self._cfg.vision_max_visual_tokens,
            "vision_max_patch_tokens": self._cfg.vision_max_visual_tokens * self._cfg.vision_spatial_merge_size**2,
            "vision_max_grid_hw": self._cfg.vision_max_grid_hw,
            "vision_alignment": self._cfg.vision_alignment,
            "vision_max_source_width": self._cfg.vision_max_source_width,
            "vision_max_source_height": self._cfg.vision_max_source_height,
            "hf_model_path": self._model_name,
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "hmm_llm_path": self._hmm_path(artifact_registry, "llm", input_sequence_length),
            "score_token_order": ["yes", "no"],
            "models": [],
        }
        weight_manifests = {
            component: os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
            for component, path in artifact_registry.get_weight_manifests(("llm", "vision_encoder")).items()
        }
        if "llm" not in weight_manifests or artifact_registry.get_craft_component("llm") is None:
            raise RuntimeError("Missing materialized Craft llm component")
        ports = artifact_registry.get_craft_port("llm", input_sequence_length)
        if not ports:
            raise RuntimeError(f"Missing Craft llm[{input_sequence_length}] port metadata")
        document["weight_manifests"] = weight_manifests
        document["backend"] = "craft"
        document["prefill_ports_path"] = os.path.relpath(ports, self._output_dir) if os.path.isabs(ports) else ports
        max_visual_tokens = max(self._cfg.vision_bucket_visual_tokens)
        max_patches, patch_cap, window = qwen_capacity_and_window(
            image_sizes=self._cfg.image_sizes,
            patch_size=self._cfg.vision_patch_size,
            merge_size=self._cfg.vision_spatial_merge_size,
            bucket_visual_tokens=self._cfg.vision_bucket_visual_tokens,
        )
        apply_dynamic_vision_config(
            document,
            artifact_registry=artifact_registry,
            output_dir=self._output_dir,
            family="qwen_vl",
            patch_capacity=patch_cap,
            window=window,
            max_patch_tokens=max_patches,
            max_image_tokens=max_visual_tokens,
            extra_model={
                "num_grid_per_side": int(self._cfg.vision_num_position_embeddings**0.5),
                "bucket_type": "visual_token_capacity",
                "max_grid_hw": self._cfg.vision_max_grid_hw,
                "max_pixels": max_visual_tokens * self._cfg.vision_alignment**2,
                "max_visual_tokens": max_visual_tokens,
                "alignment": self._cfg.vision_alignment,
                "max_source_width": self._cfg.vision_max_source_width,
                "max_source_height": self._cfg.vision_max_source_height,
            },
        )
        return document
