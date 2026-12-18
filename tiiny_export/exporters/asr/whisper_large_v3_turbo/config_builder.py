"""Runtime config builder for Whisper-large-v3-turbo exports.

Every graph reference comes from the ArtifactRegistry; every decoding constant
comes from the checkpoint's own JSON metadata, so a re-export cannot silently
drift from the model it was produced from.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.asr.whisper_large_v3_turbo.specs import (
    DECODER_OUTPUT_NAMES,
    ENCODER_INPUT_NAMES,
    WhisperExportConfig,
    decoder_onnx_input_names,
    encoder_output_names,
)
from tiiny_export.exporters.common.component_spec import ArtifactRegistry


class WhisperConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: WhisperExportConfig,
        output_dir: str,
        create_time: str,
        model_dir: str,
    ) -> None:
        self.model_name = model_name
        self.cfg = cfg
        self.output_dir = output_dir
        self.create_time = create_time
        self.model_dir = model_dir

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

    def _read_json(self, filename: str) -> dict[str, Any]:
        return json.loads((Path(self.model_dir).expanduser().resolve() / filename).read_text(encoding="utf-8"))

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        hf_config = self._read_json("config.json")
        generation = self._read_json("generation_config.json")
        preprocessor = self._read_json("preprocessor_config.json")

        decoder_layers = hf_config["decoder_layers"]
        attention_heads = hf_config["decoder_attention_heads"]
        hidden_size = hf_config["d_model"]
        head_dim = hidden_size // attention_heads
        encoder_positions = self.cfg.encoder_positions
        prefill_length = max(self.cfg.decoder_prefill_lengths)
        decode_length = self.cfg.decoder_decode_length
        cache_length = self.cfg.decoder_cache_length
        sampling_rate = preprocessor["sampling_rate"]
        hop_length = preprocessor["hop_length"]
        chunk_samples = int(preprocessor["chunk_length"] * sampling_rate)

        config_json: dict[str, Any] = {
            "runtime_type": "whisper_asr",
            "model_name": self.model_name,
            "create_time": self.create_time,
            "hf_model_dir": self.model_name,
            "tokenizer_dir": self.model_name,
            "token_embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            # Frontend: the runtime owns log-mel extraction with these constants.
            "sampling_rate": sampling_rate,
            "n_fft": preprocessor["n_fft"],
            "hop_length": hop_length,
            "num_mel_bins": hf_config["num_mel_bins"],
            "mel_frames": chunk_samples // hop_length,
            "log_mel_clamp_range": 8.0,
            "mel_fmin": 0.0,
            "mel_fmax": sampling_rate / 2,
            "encoder_conv_onnx_path": self._cpu_onnx_path(artifact_registry, "encoder_conv", "__default__"),
            "encoder_conv_input_name": "input_features",
            "encoder_conv_output_name": "hidden_states",
            "encoder_conv_dtype": "float32",
            # Encoder: fixed 30-second window, cross-attention K/V produced in-graph.
            "encoder_model_path": self._hmm_path(artifact_registry, "encoder", encoder_positions),
            "encoder_positions": encoder_positions,
            "encoder_valid_positions": hf_config["max_source_positions"],
            "hidden_size": hidden_size,
            "attention_heads": attention_heads,
            "head_dim": head_dim,
            "encoder_input_names": list(ENCODER_INPUT_NAMES),
            "encoder_attention_mask_shape": [1, 1, 1, encoder_positions],
            "encoder_output_names": encoder_output_names(decoder_layers),
            "encoder_cross_key_names": [f"cross_key_{index}" for index in range(decoder_layers)],
            "encoder_cross_value_names": [f"cross_value_{index}" for index in range(decoder_layers)],
            # Decoder: padded prefill bucket plus the single-token decode bucket.
            "decoder_prefill_path": self._hmm_path(artifact_registry, "decoder", prefill_length),
            "decoder_decode_path": self._hmm_path(artifact_registry, "decoder", decode_length),
            "decoder_prefill_length": prefill_length,
            "decoder_decode_length": decode_length,
            "decoder_layers": decoder_layers,
            "cache_length": cache_length,
            "max_target_positions": hf_config["max_target_positions"],
            "vocab_size": hf_config["vocab_size"],
            "decoder_input_names": decoder_onnx_input_names(decoder_layers),
            "decoder_output_names": list(DECODER_OUTPUT_NAMES),
            "decoder_cache_update": "inplace",
            "decoder_source_length": encoder_positions,
            "attention_mask": {
                "type": "additive_key_padding",
                "dtype": "float16",
                "visible_value": 0.0,
                "masked_value": -65504.0,
            },
            # Decoding constants applied verbatim by the runtime.
            "decoder_start_token_id": generation["decoder_start_token_id"],
            "eos_token_id": generation["eos_token_id"],
            "pad_token_id": generation["pad_token_id"],
            "no_timestamps_token_id": generation["no_timestamps_token_id"],
            "timestamp_begin_token_id": generation["no_timestamps_token_id"] + 1,
            "max_length": generation["max_length"],
            "max_initial_timestamp_index": generation["max_initial_timestamp_index"],
            "is_multilingual": generation["is_multilingual"],
            "task_to_id": generation["task_to_id"],
            "lang_to_id": generation["lang_to_id"],
            "suppress_tokens": generation["suppress_tokens"],
            "begin_suppress_tokens": generation["begin_suppress_tokens"],
        }
        weight_manifests = artifact_registry.get_weight_manifests(("encoder", "decoder"))
        if weight_manifests:
            config_json["weight_manifests"] = weight_manifests
        return config_json


__all__ = ["WhisperConfigBuilder"]
