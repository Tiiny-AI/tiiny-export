"""Runtime config builder for Gemma 4 E-series."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import apply_gemma4_dynamic_vision_config
from tiiny_export.exporters.llm.gemma4_e.specs import get_vision_metadata

from .specs import Gemma4Config


class Gemma4ConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: Gemma4Config,
        output_dir: str,
        model_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir
        self._model_dir = model_dir

    def _hmm_path(self, registry: ArtifactRegistry, key: int) -> str:
        path = registry.get_hmm("llm", key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for llm[{key}]")
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "Gemma 4 config requires exactly two sequence lengths (prefill/decode), "
                f"got {self._cfg.input_sequence_lengths!r}"
            )

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        config: dict[str, Any] = {
            "model_name": self._model_name,
            "tokenizer_dir": self._model_name,
            "context_length": self._cfg.context_length,
            "prefill_length": prefill_seq_len,
            "sliding_window": self._cfg.sliding_window,
            "num_layers": self._cfg.llm_layers,
            "num_kv_caches": self._cfg.llm_layers - self._cfg.num_kv_shared_layers,
            "input_sequence_lengths": self._cfg.input_sequence_lengths,
            "prefill_path": self._hmm_path(artifact_registry, prefill_seq_len),
            "decode_path": self._hmm_path(artifact_registry, decode_seq_len),
            "embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
        }
        # E2B/E4B feed a per-layer embedding table to the graph as well.
        if "per_layer_embedding.safetensors" in self._cfg.embeddings:
            config["per_layer_embedding_path"] = self._cfg.embeddings["per_layer_embedding.safetensors"]
        weight_manifests = {
            component: os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
            for component, path in artifact_registry.get_weight_manifests(("llm", "vision_encoder")).items()
        }
        if weight_manifests:
            config["weight_manifests"] = weight_manifests
        if self._model_dir is not None:
            meta = get_vision_metadata(self._model_dir)
            apply_gemma4_dynamic_vision_config(
                config,
                artifact_registry=artifact_registry,
                output_dir=self._output_dir,
                architecture=meta["architecture"],
                patch_capacity=meta["patch_capacity"],
                output_capacity=meta["output_capacity"],
                patch_size=meta["patch_size"],
                pooling_kernel_size=meta["pooling_kernel_size"],
                max_soft_tokens=meta["max_soft_tokens"],
            )
            config["vision"] = {
                **meta,
                **config["vision"],
                "prefill_limit": prefill_seq_len,
                "supports_multi_image": False,
            }
        return config
