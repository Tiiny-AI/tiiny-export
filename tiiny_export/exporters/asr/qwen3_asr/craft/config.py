"""SDK-free configuration dataclasses for Qwen3-ASR Craft export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def feat_extract_output_length(input_length: int) -> int:
    """Match Qwen3ASRAudioEncoder._get_feat_extract_output_lengths."""
    leave = input_length % 100
    feat = (leave - 1) // 2 + 1 if leave > 0 else 0
    out = ((feat - 1) // 2 + 1 - 1) // 2 + 1 if feat > 0 else 0
    return out + (input_length // 100) * 13


@dataclass(frozen=True)
class Qwen3ASREncoderCraftConfig:
    num_mel_bins: int = 128
    d_model: int = 896
    downsample_hidden_size: int = 480
    encoder_layers: int = 18
    encoder_attention_heads: int = 14
    encoder_ffn_dim: int = 3584
    output_dim: int = 1024
    n_window: int = 50
    max_source_positions: int = 1500
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @property
    def chunk_length(self) -> int:
        return self.n_window * 2

    @property
    def conv_out_in_features(self) -> int:
        # Three stride-2 Conv2d layers on num_mel_bins=128 -> 64 -> 32 -> 16
        h = self.num_mel_bins
        for _ in range(3):
            h = (h + 2 * 1 - 3) // 2 + 1
        return self.downsample_hidden_size * h

    @classmethod
    def from_audio_dict(cls, raw: dict[str, Any]) -> Qwen3ASREncoderCraftConfig:
        return cls(
            num_mel_bins=int(raw.get("num_mel_bins", 128)),
            d_model=int(raw.get("d_model", 896)),
            downsample_hidden_size=int(raw.get("downsample_hidden_size", 480)),
            encoder_layers=int(raw.get("encoder_layers", raw.get("num_hidden_layers", 18))),
            encoder_attention_heads=int(raw.get("encoder_attention_heads", 14)),
            encoder_ffn_dim=int(raw.get("encoder_ffn_dim", 3584)),
            output_dim=int(raw.get("output_dim", 1024)),
            n_window=int(raw.get("n_window", 50)),
            max_source_positions=int(raw.get("max_source_positions", 1500)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-5)),
        )


@dataclass(frozen=True)
class Qwen3ASRLLMCraftConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 151936
    max_position_embeddings: int = 65536
    attention_bias: bool = False
    tie_word_embeddings: bool = True

    @classmethod
    def from_text_dict(cls, raw: dict[str, Any]) -> Qwen3ASRLLMCraftConfig:
        hidden = int(raw.get("hidden_size", 1024))
        heads = int(raw.get("num_attention_heads", 16))
        return cls(
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 3072)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 28)),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            vocab_size=int(raw.get("vocab_size", 151936)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 65536)),
            attention_bias=bool(raw.get("attention_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        )


@dataclass(frozen=True)
class Qwen3ASRCraftConfig:
    encoder: Qwen3ASREncoderCraftConfig
    llm: Qwen3ASRLLMCraftConfig

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Qwen3ASRCraftConfig:
        raw = _load_json(Path(model_dir) / "config.json")
        thinker = raw.get("thinker_config", raw)
        return cls(
            encoder=Qwen3ASREncoderCraftConfig.from_audio_dict(thinker["audio_config"]),
            llm=Qwen3ASRLLMCraftConfig.from_text_dict(thinker["text_config"]),
        )
