"""Craft config for Whisper-large-v3-turbo."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WhisperCraftConfig:
    num_mel_bins: int = 128
    d_model: int = 1280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    decoder_layers: int = 4
    decoder_attention_heads: int = 20
    decoder_ffn_dim: int = 5120
    max_source_positions: int = 1500
    encoder_positions: int = 1536
    max_target_positions: int = 448
    cache_length: int = 512
    vocab_size: int = 51866
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> WhisperCraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls(
            num_mel_bins=int(raw.get("num_mel_bins", 128)),
            d_model=int(raw.get("d_model", 1280)),
            encoder_layers=int(raw.get("encoder_layers", 32)),
            encoder_attention_heads=int(raw.get("encoder_attention_heads", 20)),
            encoder_ffn_dim=int(raw.get("encoder_ffn_dim", 5120)),
            decoder_layers=int(raw.get("decoder_layers", 4)),
            decoder_attention_heads=int(raw.get("decoder_attention_heads", 20)),
            decoder_ffn_dim=int(raw.get("decoder_ffn_dim", 5120)),
            max_source_positions=int(raw.get("max_source_positions", 1500)),
            encoder_positions=1536,
            max_target_positions=int(raw.get("max_target_positions", 448)),
            cache_length=512,
            vocab_size=int(raw.get("vocab_size", 51866)),
        )
