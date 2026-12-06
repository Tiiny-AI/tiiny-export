"""Runtime config builder for Qwen3 MoE-VL."""

from __future__ import annotations

import os
from typing import Any

from safetensors.torch import load_file

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import (
    apply_dynamic_vision_config,
    qwen_capacity_and_window,
)

from .specs import Qwen3MoEVLConfig


class Qwen3MoEVLConfigBuilder:
    def __init__(
        self, *, model_name: str, cfg: Qwen3MoEVLConfig, output_dir: str, create_time: str,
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
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "Qwen3 MoE-VL config requires exactly two sequence lengths (prefill/decode), "
                f"got {self._cfg.input_sequence_lengths!r}"
            )

        token_embedding_name = self._cfg.embeddings["token_embedding.safetensors"]
        token_embedding_path = os.path.join(self._output_dir, token_embedding_name)
        token_embedding_state = load_file(token_embedding_path, device="cpu")
        embedding_weight = token_embedding_state.get("weight")
        if embedding_weight is None or embedding_weight.ndim != 2:
            raise ValueError(f"Unexpected token embedding format: {token_embedding_path}")

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        llm_prefill = self._hmm_path(artifact_registry, "llm", prefill_seq_len)
        llm_decode = self._hmm_path(artifact_registry, "llm", decode_seq_len)
        document: dict[str, Any] = {
            "model_name": self._model_name,
            "create_time": self._create_time,
            "embedding_len": int(embedding_weight.shape[1]),
            "image_token_id": 151655,
            "vision_start_token_id": 151652,
            "spatial_merge_size": self._cfg.vision_spatial_merge_size,
            "context_length": self._cfg.context_length,
            "hf_model_path": self._model_name,
            "token_embedding_path": token_embedding_name,
            "prefill_path": llm_prefill,
            "decode_path": llm_decode,
            "supports_multi_image": True,
            "flex_vision_attention_mask": True,
            "models": [],
        }
        weight_manifests = {
            component: os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
            for component, path in artifact_registry.get_weight_manifests(("llm", "vision_encoder")).items()
        }
        if "llm" not in weight_manifests or artifact_registry.get_craft_component("llm") is None:
            raise RuntimeError("Missing materialized Craft llm component")
        document["weight_manifests"] = weight_manifests
        document["backend"] = "craft"
        for mode, length in (("prefill", prefill_seq_len), ("decode", decode_seq_len)):
            path = artifact_registry.get_craft_port("llm", length)
            if not path:
                raise RuntimeError(f"Missing Craft llm[{length}] port metadata")
            document[f"{mode}_ports_path"] = os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
        max_patches, patch_cap, window = qwen_capacity_and_window(
            image_sizes=self._cfg.image_sizes,
            patch_size=self._cfg.vision_patch_size,
            merge_size=self._cfg.vision_spatial_merge_size,
        )
        apply_dynamic_vision_config(
            document,
            artifact_registry=artifact_registry,
            output_dir=self._output_dir,
            family="qwen_vl",
            patch_capacity=patch_cap,
            window=window,
            max_patch_tokens=max_patches,
            max_image_tokens=max_patches // self._cfg.vision_spatial_merge_size**2,
            extra_model={"num_grid_per_side": int(self._cfg.vision_num_position_embeddings**0.5)},
        )
        return document
