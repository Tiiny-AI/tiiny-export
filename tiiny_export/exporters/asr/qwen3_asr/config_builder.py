"""Runtime config builder for Qwen3-ASR exports."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.asr.qwen3_asr.specs import Qwen3ASRConfig
from tiiny_export.exporters.common.component_spec import ArtifactRegistry


class Qwen3ASRConfigBuilder:
    def __init__(self, *, model_name: str, cfg: Qwen3ASRConfig, output_dir: str, create_time: str) -> None:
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
            "hf_model_dir": self.model_name,
            "prefill_length": prefill_seq_len,
            "context_length": self.cfg.llm_max_sequence_length,
            "timestamp_token_id": 151705,
            "timestamp_segment_time": 80,
            "token_embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "korean_dict": self.cfg.embeddings["korean_dict_jieba.dict"],
            "models": [],
        }
        for audio_length in self.cfg.encoder_input_sequence_lengths:
            config_json["models"].append(
                {
                    "audio_length": audio_length,
                    "encoder_model_path": self._hmm_path(artifact_registry, "encoder", audio_length),
                }
            )
        if len(self.cfg.llm_input_sequence_lengths) == 1:
            config_json["thinker_model_path"] = self._hmm_path(artifact_registry, "llm", prefill_seq_len)
        else:
            config_json["thinker_model_prefill_path"] = self._hmm_path(artifact_registry, "llm", prefill_seq_len)
            config_json["thinker_model_decode_path"] = self._hmm_path(artifact_registry, "llm", decode_seq_len)
        weight_manifests = artifact_registry.get_weight_manifests(("encoder", "llm"))
        if weight_manifests:
            config_json["weight_manifests"] = weight_manifests
        return config_json
