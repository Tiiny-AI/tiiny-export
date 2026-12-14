"""Runtime config builder for FireRed OCR."""

from __future__ import annotations

import os
from typing import Any

from safetensors.torch import load_file

from tiiny_export.exporters.common.component_spec import ArtifactRegistry


class FireRedOCRConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: Any,
        output_dir: str,
        create_time: str,
    ) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir
        self._create_time = create_time

    def _relpath(self, path: str) -> str:
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        return self._relpath(path)

    def _port_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_craft_port(component, key)
        if not path:
            raise RuntimeError(f"Missing Craft {component}[{key}] port metadata")
        return self._relpath(path)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "FireRed OCR config requires exactly two sequence lengths (prefill/decode), "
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
        prefill_path = self._hmm_path(artifact_registry, "llm", prefill_seq_len)
        decode_path = self._hmm_path(artifact_registry, "llm", decode_seq_len)
        models = []
        for image_size in self._cfg.image_sizes:
            width, height = (int(value) for value in image_size.split(":"))
            if width % self._cfg.vision_patch_size or height % self._cfg.vision_patch_size:
                raise ValueError(
                    f"Vision size must be divisible by patch_size={self._cfg.vision_patch_size}: {width}x{height}"
                )
            grid_h = height // self._cfg.vision_patch_size
            grid_w = width // self._cfg.vision_patch_size
            max_patch_tokens = grid_h * grid_w
            models.append(
                {
                    "image_width": width,
                    "image_height": height,
                    "hmm_vision_path": self._hmm_path(artifact_registry, "vision_encoder", image_size),
                    "hmm_prefill_path": prefill_path,
                    "hmm_decode_path": decode_path,
                    "max_patch_tokens": max_patch_tokens,
                    "max_image_tokens": max_patch_tokens // self._cfg.vision_spatial_merge_size**2,
                    "max_grid_hw": max(grid_h, grid_w),
                    "num_grid_per_side": int(self._cfg.vision_num_position_embeddings**0.5),
                    "vision_ports_path": self._port_path(artifact_registry, "vision_encoder", image_size),
                }
            )

        packages = artifact_registry.get_weight_packages()
        for comp in ("vision_encoder", "llm"):
            if comp not in packages or artifact_registry.get_craft_component(comp) is None:
                raise RuntimeError(f"Missing materialized Craft {comp} component")

        return {
            "model_name": self._model_name,
            "create_time": self._create_time,
            "image_token_id": 151655,
            "vision_start_token_id": 151652,
            "eos_token_ids": [151645],
            "num_llm_layers": self._cfg.llm_layers,
            "spatial_merge_size": 2,
            "context_length": self._cfg.context_length,
            "embedding_len": int(embedding_weight.shape[1]),
            "hf_model_path": self._model_name,
            "token_embedding_path": token_embedding_name,
            "supports_multi_image": True,
            "flex_vision_attention_mask": True,
            "models": models,
            "backend": "craft",
            "weight_package_path": self._relpath(packages["llm"]["index"]),
            "vision_weight_package_path": self._relpath(packages["vision_encoder"]["index"]),
            "weight_packages": {
                comp: self._relpath(packages[comp]["index"]) for comp in ("vision_encoder", "llm")
            },
            "prefill_path": prefill_path,
            "decode_path": decode_path,
            "prefill_ports_path": self._port_path(artifact_registry, "llm", prefill_seq_len),
            "decode_ports_path": self._port_path(artifact_registry, "llm", decode_seq_len),
        }
