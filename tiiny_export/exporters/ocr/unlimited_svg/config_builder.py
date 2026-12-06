"""Runtime config builder for Unlimited-SVG Craft packages."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import TOKEN_EMBEDDING_ASSET, VISION_TOKEN_ASSET, UnlimitedSVGConfig


class UnlimitedSVGConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_type: str,
        cfg: UnlimitedSVGConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self._model_name = model_name
        self._model_type = model_type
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
                "Unlimited-SVG config requires exactly two sequence lengths (prefill/decode), "
                f"got {self._cfg.input_sequence_lengths!r}"
            )

        packages = artifact_registry.get_weight_packages()
        for component in ("sam_encoder", "clip_projector", "text_encoder"):
            if component not in packages or artifact_registry.get_craft_component(component) is None:
                raise RuntimeError(f"Missing materialized Craft {component} component")

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)

        vision_profiles = []
        for image_size in self._cfg.image_sizes:
            bucket_key = str(image_size)
            vision_profiles.append(
                {
                    "image_size": image_size,
                    "sam_hmm_path": self._hmm_path(artifact_registry, "sam_encoder", bucket_key),
                    "sam_ports_path": self._port_path(artifact_registry, "sam_encoder", bucket_key),
                    "clip_hmm_path": self._hmm_path(artifact_registry, "clip_projector", bucket_key),
                    "clip_ports_path": self._port_path(artifact_registry, "clip_projector", bucket_key),
                }
            )

        return {
            "model_name": self._model_name,
            "model_type": self._model_type,
            "backend": "craft",
            "create_time": self._create_time,
            "tokenizer_dir": self._model_name,
            "context_length": self._cfg.context_length,
            "prefill_length": prefill_seq_len,
            "num_layers": self._cfg.llm_layers,
            "hidden_size": self._cfg.hidden_size,
            "num_attention_heads": self._cfg.num_attention_heads,
            "num_key_value_heads": self._cfg.num_key_value_heads,
            "head_dim": self._cfg.head_dim,
            "vocab_size": self._cfg.vocab_size,
            "input_sequence_lengths": list(self._cfg.input_sequence_lengths),
            "prefill_path": self._hmm_path(artifact_registry, "text_encoder", prefill_seq_len),
            "decode_path": self._hmm_path(artifact_registry, "text_encoder", decode_seq_len),
            "prefill_ports_path": self._port_path(artifact_registry, "text_encoder", prefill_seq_len),
            "decode_ports_path": self._port_path(artifact_registry, "text_encoder", decode_seq_len),
            "weight_package_path": self._relpath(packages["text_encoder"]["index"]),
            "weight_packages": {
                comp: self._relpath(packages[comp]["index"])
                for comp in ("sam_encoder", "clip_projector", "text_encoder")
            },
            "token_embedding_path": self._cfg.embeddings[TOKEN_EMBEDDING_ASSET],
            "keep_all_logits": False,
            "vision": {
                "enabled": True,
                "crop_mode": False,
                "image_sizes": list(self._cfg.image_sizes),
                "profiles": vision_profiles,
                "sam_weight_package_path": self._relpath(packages["sam_encoder"]["index"]),
                "clip_weight_package_path": self._relpath(packages["clip_projector"]["index"]),
                "vision_asset_path": VISION_TOKEN_ASSET,
            },
        }
