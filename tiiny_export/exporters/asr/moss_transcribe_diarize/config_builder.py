"""Runtime config builder for MOSS-Transcribe-Diarize exports."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import MossTranscribeDiarizeExportConfig


class MossTranscribeDiarizeConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: MossTranscribeDiarizeExportConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self.model_name = model_name
        self.cfg = cfg
        self.output_dir = output_dir
        self.create_time = create_time

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    @staticmethod
    def _cpu_onnx_path(registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_onnx(component, key)
        if not path:
            raise RuntimeError(f"Missing required CPU ONNX artifact for {component}[{key}]")
        return os.path.basename(path)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        prefill_lengths = sorted(length for length in self.cfg.llm_input_sequence_lengths if length != 1)
        encoder_lengths = sorted(self.cfg.encoder_transformer_sequence_lengths)
        config: dict[str, Any] = {
            "runtime_type": "moss_transcribe_diarize",
            "model_name": self.model_name,
            "create_time": self.create_time,
            "hf_model_dir": self.model_name,
            "tokenizer_dir": self.model_name,
            "token_embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "audio_token_id": 151671,
            "audio_tokens_per_second": 12.5,
            "audio_merge_size": 4,
            "time_marker_every_seconds": 5,
            "enable_time_marker": True,
            "sampling_rate": 16000,
            "audio_chunk_seconds": 30,
            "audio_chunk_samples": 480000,
            "input_feature_shape": [1, 80, 3000],
            "encoder_conv_output_shape": [1, 1500, 1024],
            "audio_embedding_shape": [1, 375, 1024],
            "hidden_size": 1024,
            "encoder_conv_input_name": "input_features",
            "encoder_conv_output_name": "hidden_states",
            "encoder_conv_dtype": "float32",
            "context_length": self.cfg.llm_max_sequence_length,
            "prefill_lengths": prefill_lengths,
            "encoder_conv_onnx_path": self._cpu_onnx_path(
                artifact_registry,
                "encoder_conv",
                "__default__",
            ),
            "encoder_transformer_profiles": [
                {
                    "encoder_length": length,
                    "audio_token_capacity": length // 4,
                    "hidden_state_shape": [1, length, 1024],
                    "attention_mask_shape": [1, 1, 1, length],
                    "audio_embedding_shape": [1, length // 4, 1024],
                    "model_path": self._hmm_path(
                        artifact_registry,
                        "encoder_transformer",
                        length,
                    ),
                }
                for length in encoder_lengths
            ],
            "encoder_routing": {
                "type": "smallest_fit",
                "true_encoder_length_multiplier": 4,
            },
            "encoder_attention_mask": {
                "type": "additive_key_padding",
                "dtype": "float16",
                "visible_value": 0.0,
                "masked_value": -65504.0,
            },
            "thinker_model_decode_path": self._hmm_path(artifact_registry, "llm", 1),
            "thinker_model_prefill_paths": [
                {
                    "input_length": length,
                    "model_path": self._hmm_path(artifact_registry, "llm", length),
                }
                for length in prefill_lengths
            ],
        }
        weight_manifests = artifact_registry.get_weight_manifests(("encoder_transformer", "llm"))
        if weight_manifests:
            config["weight_manifests"] = weight_manifests
        return config
