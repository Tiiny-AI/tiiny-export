"""SDK-free configuration dataclasses for Qwen3-TTS Craft export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Qwen3TTSTalkerCraftConfig:
    """Architecture parameters for Qwen3-TTS talker LM."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocab_size: int
    text_hidden_size: int
    text_vocab_size: int
    attention_bias: bool = False
    hidden_act: str = "silu"

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
            self.vocab_size,
            self.text_hidden_size,
        )
        if min(positive) <= 0:
            raise ValueError("Qwen3-TTS talker dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("talker num_attention_heads must divide evenly by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("talker head_dim must be even")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen3TTSTalkerCraftConfig:
        heads = int(raw["num_attention_heads"])
        hidden = int(raw["hidden_size"])
        return cls(
            hidden_size=hidden,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or (hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            vocab_size=int(raw["vocab_size"]),
            text_hidden_size=int(raw.get("text_hidden_size", hidden)),
            text_vocab_size=int(raw.get("text_vocab_size", 0)),
            attention_bias=bool(raw.get("attention_bias", False)),
            hidden_act=str(raw.get("hidden_act", "silu")),
        )


@dataclass(frozen=True)
class Qwen3TTSCodePredictorCraftConfig:
    """Architecture parameters for Qwen3-TTS autoregressive code predictor."""

    hidden_size: int
    talker_hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocab_size: int
    num_code_groups: int = 16
    attention_bias: bool = False
    hidden_act: str = "silu"

    @property
    def num_steps(self) -> int:
        return self.num_code_groups - 1

    @property
    def has_projection(self) -> bool:
        return self.hidden_size != self.talker_hidden_size

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.talker_hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
            self.vocab_size,
        )
        if min(positive) <= 0:
            raise ValueError("Qwen3-TTS code predictor dimensions and layer counts must be positive")
        if self.num_code_groups < 2:
            raise ValueError("num_code_groups must be >= 2")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("code_predictor num_attention_heads must divide evenly by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("code_predictor head_dim must be even")

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, talker_hidden_size: int) -> Qwen3TTSCodePredictorCraftConfig:
        heads = int(raw["num_attention_heads"])
        hidden = int(raw["hidden_size"])
        return cls(
            hidden_size=hidden,
            talker_hidden_size=int(talker_hidden_size),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads") or heads),
            head_dim=int(raw.get("head_dim") or (hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            vocab_size=int(raw["vocab_size"]),
            num_code_groups=int(raw.get("num_code_groups", 16)),
            attention_bias=bool(raw.get("attention_bias", False)),
            hidden_act=str(raw.get("hidden_act", "silu")),
        )


@dataclass(frozen=True)
class Qwen3TTSTokenizerDecoderCraftConfig:
    """Architecture parameters for Qwen3-TTS 12Hz streaming tokenizer decoder and postprocessor."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    sliding_window: int
    attention_bias: bool
    codebook_dim: int
    codebook_size: int
    num_quantizers: int
    latent_dim: int
    decoder_dim: int
    upsampling_ratios: tuple[int, ...]
    upsample_rates: tuple[int, ...]

    @property
    def embedding_dim(self) -> int:
        return self.codebook_dim // 2

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def pre_conv_history(self) -> int:
        return 2

    @property
    def convnext_history(self) -> int:
        return 6

    @property
    def feature_upsample(self) -> int:
        return math.prod(self.upsampling_ratios)

    @property
    def waveform_upsample(self) -> int:
        return math.prod(self.upsample_rates)

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
            self.sliding_window,
            self.codebook_dim,
            self.codebook_size,
            self.num_quantizers,
            self.latent_dim,
            self.decoder_dim,
        )
        if min(positive) <= 0:
            raise ValueError("Tokenizer decoder dimensions and counts must be positive")
        if self.codebook_dim % 2:
            raise ValueError("codebook_dim must be even")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("decoder num_attention_heads must divide evenly by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("decoder head_dim must be even")
        if not self.upsampling_ratios or any(r <= 0 for r in self.upsampling_ratios):
            raise ValueError("upsampling_ratios must be non-empty positive integers")
        if not self.upsample_rates or any(r <= 0 for r in self.upsample_rates):
            raise ValueError("upsample_rates must be non-empty positive integers")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen3TTSTokenizerDecoderCraftConfig:
        heads = int(raw["num_attention_heads"])
        hidden = int(raw["hidden_size"])
        return cls(
            hidden_size=hidden,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or (hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 8000)),
            sliding_window=int(raw.get("sliding_window", 72)),
            attention_bias=bool(raw.get("attention_bias", False)),
            codebook_dim=int(raw["codebook_dim"]),
            codebook_size=int(raw.get("codebook_size", 2048)),
            num_quantizers=int(raw.get("num_quantizers", 16)),
            latent_dim=int(raw.get("latent_dim", 1024)),
            decoder_dim=int(raw.get("decoder_dim", 1536)),
            upsampling_ratios=tuple(int(v) for v in raw.get("upsampling_ratios", (2, 2))),
            upsample_rates=tuple(int(v) for v in raw.get("upsample_rates", (8, 5, 4, 3))),
        )


@dataclass(frozen=True)
class Qwen3TTSTokenizerEncoderCraftConfig:
    """Architecture parameters for Qwen3-TTS 12Hz Mimi transformer encoder."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    norm_eps: float
    rope_theta: float
    max_position_embeddings: int

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
        )
        if min(positive) <= 0:
            raise ValueError("Tokenizer encoder dimensions and counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("encoder num_attention_heads must divide evenly by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("encoder head_dim must be even")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen3TTSTokenizerEncoderCraftConfig:
        heads = int(raw["num_attention_heads"])
        hidden = int(raw["hidden_size"])
        return cls(
            hidden_size=hidden,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads") or heads),
            head_dim=int(raw.get("head_dim") or (hidden // heads)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 8000)),
        )


@dataclass(frozen=True)
class Qwen3TTSCraftConfig:
    """Full structural configuration parsed from Qwen3-TTS model & tokenizer configs."""

    talker: Qwen3TTSTalkerCraftConfig
    code_predictor: Qwen3TTSCodePredictorCraftConfig
    tokenizer_decoder: Qwen3TTSTokenizerDecoderCraftConfig
    tokenizer_encoder: Qwen3TTSTokenizerEncoderCraftConfig | None = None

    @classmethod
    def from_dicts(
        cls,
        raw_model: dict[str, Any],
        raw_tokenizer: dict[str, Any],
    ) -> Qwen3TTSCraftConfig:
        talker_raw = dict(raw_model["talker_config"])
        talker = Qwen3TTSTalkerCraftConfig.from_dict(talker_raw)
        pred_raw = dict(talker_raw["code_predictor_config"])
        code_predictor = Qwen3TTSCodePredictorCraftConfig.from_dict(
            pred_raw, talker_hidden_size=talker.hidden_size
        )
        dec_cfg = Qwen3TTSTokenizerDecoderCraftConfig.from_dict(raw_tokenizer["decoder_config"])
        enc_raw = raw_tokenizer.get("encoder_config")
        enc_cfg = Qwen3TTSTokenizerEncoderCraftConfig.from_dict(enc_raw) if enc_raw else None
        return cls(
            talker=talker,
            code_predictor=code_predictor,
            tokenizer_decoder=dec_cfg,
            tokenizer_encoder=enc_cfg,
        )

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        tokenizer_dir: str | Path | None = None,
    ) -> Qwen3TTSCraftConfig:
        root = Path(model_dir)
        tok_root = Path(tokenizer_dir) if tokenizer_dir is not None else (root / "speech_tokenizer")
        raw_model = json.loads((root / "config.json").read_text(encoding="utf-8"))
        raw_tokenizer = json.loads((tok_root / "config.json").read_text(encoding="utf-8"))
        return cls.from_dicts(raw_model, raw_tokenizer)
