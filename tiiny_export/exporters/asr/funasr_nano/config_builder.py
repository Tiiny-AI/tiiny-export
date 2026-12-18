"""Runtime config builder for FunASR Nano exports."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.asr.funasr_nano.specs import FunASRConfig
from tiiny_export.exporters.common.component_spec import ArtifactRegistry


class FunASRConfigBuilder:
    def __init__(self, *, model_name: str, cfg: FunASRConfig, output_dir: str, create_time: str) -> None:
        self.model_name = model_name
        self.cfg = cfg
        self.output_dir = output_dir
        self.create_time = create_time

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: int) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        if os.path.isabs(path):
            return os.path.relpath(path, self.output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        prefill_seq_len = max(self.cfg.llm_input_sequence_lengths)
        decode_seq_len = min(self.cfg.llm_input_sequence_lengths)
        config_json: dict[str, Any] = {
            "model_name": self.model_name,
            "create_time": self.create_time,
            "audio_dim": 256,
            "hf_model_dir": "Qwen3-0.6B",
            "tokenizer_dir": "Qwen3-0.6B",
            "generation_config_path": "Qwen3-0.6B/generation_config.json",
            "token_embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "prefill_hmm_path": self._hmm_path(artifact_registry, "llm", prefill_seq_len),
            "decode_hmm_path": self._hmm_path(artifact_registry, "llm", decode_seq_len),
            "prefill_length": prefill_seq_len,
            "context_length": self.cfg.llm_max_sequence_length,
            "num_layer": self.cfg.llm_layer_num,
            "embedding_length": 1024,
            "models": [],
        }
        for audio_length in self.cfg.audio_encoder_input_sequence_lengths:
            config_json["models"].append(
                {"audio_encoder_hmm_path": self._hmm_path(artifact_registry, "audio_encoder", audio_length)}
            )
        weight_manifests = artifact_registry.get_weight_manifests(("audio_encoder", "llm"))
        if weight_manifests:
            config_json["weight_manifests"] = weight_manifests
        return config_json
