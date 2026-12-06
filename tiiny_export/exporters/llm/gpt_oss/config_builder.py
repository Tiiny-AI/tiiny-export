"""Runtime config builder for GPT-OSS."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import GptOssConfig


class GptOssConfigBuilder:
    def __init__(self, *, model_name: str, cfg: GptOssConfig, output_dir: str) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir

    def _hmm_path(self, registry: ArtifactRegistry, key: int) -> str:
        path = registry.get_hmm("llm", key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for llm[{key}]")
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "GPT-OSS config requires exactly two sequence lengths (prefill/decode), "
                f"got {self._cfg.input_sequence_lengths!r}"
            )

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        return {
            "model_name": self._model_name,
            "tokenizer_dir": self._model_name,
            "context_length": self._cfg.context_length,
            "prefill_length": prefill_seq_len,
            "sliding_window": self._cfg.sliding_window,
            "num_layers": self._cfg.llm_layers,
            "input_sequence_lengths": self._cfg.input_sequence_lengths,
            "prefill_path": self._hmm_path(artifact_registry, prefill_seq_len),
            "decode_path": self._hmm_path(artifact_registry, decode_seq_len),
            "embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
        }
