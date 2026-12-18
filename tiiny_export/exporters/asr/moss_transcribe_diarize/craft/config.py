"""Configuration for MOSS-Transcribe-Diarize Craft export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MossAudioCraftConfig:
    num_mel_bins: int = 80
    d_model: int = 1024
    encoder_layers: int = 24
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    max_source_positions: int = 1500
    audio_merge_size: int = 4
    llm_hidden_size: int = 1024
    layer_norm_eps: float = 1e-5
    adaptor_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads


@dataclass(frozen=True)
class MossLLMCraftConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    attention_bias: bool = False


@dataclass(frozen=True)
class MossCraftConfig:
    audio: MossAudioCraftConfig
    llm: MossLLMCraftConfig

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> MossCraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        ac = raw["audio_config"]
        tc = raw["text_config"]
        return cls(
            audio=MossAudioCraftConfig(
                num_mel_bins=int(ac.get("num_mel_bins", 80)),
                d_model=int(ac["d_model"]),
                encoder_layers=int(ac["encoder_layers"]),
                encoder_attention_heads=int(ac["encoder_attention_heads"]),
                encoder_ffn_dim=int(ac["encoder_ffn_dim"]),
                max_source_positions=int(ac.get("max_source_positions", 1500)),
                audio_merge_size=int(raw.get("audio_merge_size", 4)),
                llm_hidden_size=int(tc["hidden_size"]),
                adaptor_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            ),
            llm=MossLLMCraftConfig(
                vocab_size=int(tc["vocab_size"]),
                hidden_size=int(tc["hidden_size"]),
                intermediate_size=int(tc["intermediate_size"]),
                num_hidden_layers=int(tc["num_hidden_layers"]),
                num_attention_heads=int(tc["num_attention_heads"]),
                num_key_value_heads=int(tc["num_key_value_heads"]),
                head_dim=int(tc["head_dim"]),
                rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
                rope_theta=float(tc.get("rope_theta", 1000000.0)),
                attention_bias=bool(tc.get("attention_bias", False)),
            ),
        )
