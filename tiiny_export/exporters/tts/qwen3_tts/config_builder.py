"""Runtime config builder for Qwen3-TTS exports."""

from __future__ import annotations

import json
import os
from math import prod
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.tts.qwen3_tts.specs import Qwen3TTSConfig, craft_components_for_config

from .streaming import StreamingDecoderConfig


class Qwen3TTSConfigBuilder:
    def __init__(self, *, model_name: str, cfg: Qwen3TTSConfig, output_dir: str) -> None:
        self.model_name = model_name
        self.cfg = cfg
        self.output_dir = output_dir

    def _config_hmm_path(self, path: str | None, label: str) -> str:
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {label}")
        if os.path.isabs(path):
            return os.path.relpath(path, self.output_dir)
        return path

    @staticmethod
    def _onnx_basename(path: str | None, label: str) -> str:
        if not path:
            raise RuntimeError(f"Missing required ONNX artifact for {label}")
        return os.path.basename(path)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        prefill_seq_len = max(self.cfg.input_sequence_lengths)
        decode_seq_len = min(self.cfg.input_sequence_lengths)
        tokenizer_config_path = os.path.join(self.output_dir, self.model_name, "speech_tokenizer", "config.json")
        with open(tokenizer_config_path, encoding="utf-8") as stream:
            decoder = json.load(stream)["decoder_config"]
        if len(self.cfg.tokenizer_input_code_lengths) != 1:
            raise ValueError("Streaming tokenizer decoder requires one chunk bucket")
        chunk_size = self.cfg.tokenizer_input_code_lengths[0]
        max_attention_length = 72
        streaming = StreamingDecoderConfig(
            chunk_size=chunk_size,
            num_layers=decoder["num_hidden_layers"],
            num_heads=decoder["num_key_value_heads"],
            head_dim=decoder["head_dim"],
            sliding_window=decoder["sliding_window"],
            cache_capacity=2048,
            codebook_count=decoder["num_quantizers"],
            embedding_dim=decoder["codebook_dim"] // 2,
            codebook_dim=decoder["codebook_dim"],
            latent_dim=decoder["latent_dim"],
            upsampling_ratios=tuple(decoder["upsampling_ratios"]),
            max_position_embeddings=decoder["max_position_embeddings"],
            max_attention_length=max_attention_length,
            waveform_upsample=prod(decoder["upsample_rates"]),
        )
        postprocessor_length = streaming.postprocessor_overlap + streaming.chunk_size * prod(
            streaming.upsampling_ratios
        )
        if self.cfg.tokenizer_postprocessor_input_sequence_length != postprocessor_length:
            raise ValueError("Tokenizer postprocessor length does not match streaming decoder")

        config_json: dict[str, Any] = {
            "model_name": self.model_name,
            "prefill_length": prefill_seq_len,
            "context_length": self.cfg.context_length,
            "speech_tokenizer_dir": f"{self.model_name}/speech_tokenizer",
            "hf_tokenizer_dir": self.model_name,
            "tts_bos_token_id": 151672,
            "tts_eos_token_id": 151673,
            "tts_pad_token_id": 151671,
            "codec_bos_id": 2149,
            "codec_eos_token_id": 2150,
            "codec_think_id": 2154,
            "codec_nothink_id": 2155,
            "codec_pad_id": 2148,
            "codec_think_bos_id": 2156,
            "codec_think_eos_id": 2157,
            "codec_language_id": {
                "chinese": 2055,
                "english": 2050,
                "german": 2053,
                "italian": 2070,
                "portuguese": 2071,
                "spanish": 2054,
                "japanese": 2058,
                "korean": 2064,
                "french": 2061,
                "russian": 2069,
                "beijing_dialect": 2074,
                "sichuan_dialect": 2062,
            },
            "spk_id": {
                "serena": 3066,
                "vivian": 3065,
                "uncle_fu": 3010,
                "ryan": 3061,
                "aiden": 2861,
                "ono_anna": 2873,
                "sohee": 2864,
                "eric": 2875,
                "dylan": 2878,
            },
            "spk_is_dialect": {
                "serena": False,
                "vivian": False,
                "uncle_fu": False,
                "ryan": False,
                "aiden": False,
                "ono_anna": False,
                "sohee": False,
                "eric": "sichuan_dialect",
                "dylan": "beijing_dialect",
            },
            "proj_embedding_path": self.cfg.embedding_names["proj_embedding"],
            "codec_embedding_path": self.cfg.embedding_names["codec_embedding"],
            "codec_predictor_embedding_path": self.cfg.embedding_names["codec_predictor_embedding"],
            "prefill_hmm_path": self._config_hmm_path(
                artifact_registry.get_hmm("talker", prefill_seq_len), "talker prefill"
            ),
            "decode_hmm_path": self._config_hmm_path(
                artifact_registry.get_hmm("talker", decode_seq_len), "talker decode"
            ),
            "codec_predictor_merged_hmm_path": self._config_hmm_path(
                artifact_registry.get_hmm("codec_predictor", "__default__"), "codec predictor"
            ),
            "support_instruct": self.cfg.support_intruct,
            "model_type": self.cfg.model_type,
            "speaker_encoder_sample_rate": 24000,
            "speech_tokenizer_input_sample_rate": 24000,
            "speech_tokenizer_output_sample_rate": 24000,
            "speech_tokenizer_downsample_rate": 1920,
            "speech_tokenizer_first_embedding_path": self.cfg.embedding_names["speech_embedding_first"],
            "speech_tokenizer_rest_embedding_path": self.cfg.embedding_names["speech_embedding_rest"],
            "speech_tokenizer_decoder_streaming": streaming.to_dict(),
            "speech_tokenizer_decoder_postprocessors": [
                {
                    "input_sequence_length": self.cfg.tokenizer_postprocessor_input_sequence_length,
                    "decoder_hmm_path": self._config_hmm_path(
                        artifact_registry.get_hmm("tokenizer_decoder_postprocessor", "__default__"),
                        "tokenizer decoder postprocessor",
                    ),
                }
            ],
            "speech_tokenizer_decoders": [],
        }

        for code_length in self.cfg.tokenizer_input_code_lengths:
            config_json["speech_tokenizer_decoders"].append(
                {
                    "code_length": code_length,
                    "decoder_hmm_path": self._config_hmm_path(
                        artifact_registry.get_hmm("tokenizer_decoder", code_length),
                        f"tokenizer decoder {code_length}",
                    ),
                }
            )

        if self.cfg.model_type == "voice_clone":
            config_json["speaker_encoder_onnx_path"] = self._onnx_basename(
                artifact_registry.get_onnx("speaker_embedding_cpu", "__default__"), "speaker embedding"
            )
            config_json["speech_tokenizer_encoder_onnx_path"] = self._onnx_basename(
                artifact_registry.get_onnx("tokenizer_encoder_cpu", "__default__"), "tokenizer encoder cpu"
            )
            config_json["speech_tokenizer_encoder_head_onnx_path"] = self._onnx_basename(
                artifact_registry.get_onnx("tokenizer_encoder_head_cpu", "__default__"),
                "tokenizer encoder head cpu",
            )
            config_json["speech_tokenizer_encoder_hmm_path"] = self._config_hmm_path(
                artifact_registry.get_hmm("tokenizer_encoder", "__default__"), "tokenizer encoder"
            )

        weight_manifests = artifact_registry.get_weight_manifests(craft_components_for_config(self.cfg))
        if weight_manifests:
            config_json["weight_manifests"] = {
                name: (os.path.relpath(path, self.output_dir) if self.output_dir and os.path.isabs(path) else path)
                for name, path in weight_manifests.items()
            }

        return config_json
