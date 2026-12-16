"""SDK-free configuration dataclasses and streaming codec geometry for VibeVoice Craft."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _parse_depths(raw: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(raw, str):
        return tuple(int(part) for part in raw.split("-"))
    return tuple(int(part) for part in raw)


def streaming_conv_spec(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    groups: int,
) -> tuple[int, int, int]:
    """Return ``(effective_kernel, extra_left_pad, context_size)`` matching ``StreamingConv``."""
    eff_kernel = int(kernel_size)
    extra = 0
    if groups > 1 and (out_channels * (in_channels // groups) * eff_kernel) % 64 != 0:
        while (out_channels * (in_channels // groups) * eff_kernel) % 64 != 0:
            eff_kernel += 1
        extra = eff_kernel - int(kernel_size)
    context = (int(kernel_size) - int(stride)) + extra
    if context <= 0:
        raise ValueError(
            f"Streaming convolution requires positive history (got k={kernel_size}, s={stride}, extra={extra})"
        )
    return eff_kernel, extra, context


@dataclass(frozen=True)
class VibeVoiceLanguageConfig:
    """Architecture parameters for VibeVoice Qwen2 language backbones."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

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
            self.vocab_size,
            self.max_position_embeddings,
        )
        if min(positive) <= 0:
            raise ValueError("VibeVoice language dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for half-rotate RoPE")

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, num_hidden_layers: int | None = None) -> VibeVoiceLanguageConfig:
        layers = int(raw["num_hidden_layers"]) if num_hidden_layers is None else int(num_hidden_layers)
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=layers,
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 65536)),
        )


@dataclass(frozen=True)
class VibeVoiceDiffusionConfig:
    """Architecture and DPM-Solver++ scheduler parameters for VibeVoice diffusion head."""

    hidden_size: int
    head_layers: int
    head_ffn_ratio: float
    rms_norm_eps: float
    latent_size: int
    scheduler_config: dict[str, Any]
    frequency_embedding_size: int = 256

    @property
    def ffn_dim(self) -> int:
        return int(self.hidden_size * self.head_ffn_ratio)

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.head_layers, self.latent_size, self.frequency_embedding_size) <= 0:
            raise ValueError("VibeVoice diffusion head dimensions must be positive")
        if self.ffn_dim <= 0:
            raise ValueError("VibeVoice diffusion ffn_dim must be positive")
        if self.frequency_embedding_size % 2:
            raise ValueError("frequency_embedding_size must be even")

    @classmethod
    def from_model_dict(cls, source: dict[str, Any]) -> VibeVoiceDiffusionConfig:
        from ..assets import diffusion_scheduler_config

        head = source["diffusion_head_config"]
        return cls(
            hidden_size=int(head["hidden_size"]),
            head_layers=int(head["head_layers"]),
            head_ffn_ratio=float(head["head_ffn_ratio"]),
            rms_norm_eps=float(head.get("rms_norm_eps", 1e-5)),
            latent_size=int(head.get("latent_size", 64)),
            scheduler_config=diffusion_scheduler_config(source),
        )


@dataclass(frozen=True)
class VibeVoiceCodecConfig:
    """Configuration for VibeVoice causal streaming tokenizer encoder or decoder."""

    channels: int
    dimension: int
    n_filters: int
    ratios: tuple[int, ...]
    depths: tuple[int, ...]
    is_decoder: bool
    causal: bool = True
    pad_mode: str = "constant"
    conv_norm: str = "none"
    conv_bias: bool = True
    layernorm: str = "RMSNorm"
    layernorm_eps: float = 1e-5
    layernorm_elementwise_affine: bool = True
    mixer_layer: str = "depthwise_conv"
    layer_scale_init_value: float = 1e-6
    disable_last_norm: bool = True
    trim_right_ratio: float = 1.0
    kernel_size: int = 7
    last_kernel_size: int = 7
    ffn_expansion: int = 4

    @property
    def hop_length(self) -> int:
        return math.prod(self.ratios)

    def __post_init__(self) -> None:
        if min(self.channels, self.dimension, self.n_filters, self.kernel_size, self.last_kernel_size) <= 0:
            raise ValueError("Codec dimensions must be positive")
        if not self.ratios or any(r <= 0 for r in self.ratios):
            raise ValueError("Codec ratios must be non-empty positive ints")
        if len(self.depths) != len(self.ratios) + 1 or any(d < 0 for d in self.depths):
            raise ValueError("Codec depths must match len(ratios) + 1")
        if not self.causal or self.pad_mode != "constant" or self.conv_norm != "none":
            raise ValueError("Streaming Craft codec requires causal=True, pad_mode='constant', conv_norm='none'")
        if self.trim_right_ratio != 1.0:
            raise ValueError("Streaming Craft codec requires trim_right_ratio == 1.0")
        if self.layernorm not in ("RMSNorm", "LN"):
            raise ValueError(f"Unsupported codec layernorm: {self.layernorm}")
        if self.mixer_layer not in ("conv", "depthwise_conv"):
            raise ValueError(f"Unsupported codec mixer_layer: {self.mixer_layer}")

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, is_decoder: bool) -> VibeVoiceCodecConfig:
        enc_ratios = tuple(int(v) for v in raw.get("encoder_ratios", (8, 5, 5, 4, 2, 2)))
        enc_depths = _parse_depths(raw.get("encoder_depths", "3-3-3-3-3-3-8"))
        if is_decoder:
            dec_ratios_raw = raw.get("decoder_ratios")
            ratios = tuple(int(v) for v in dec_ratios_raw) if dec_ratios_raw is not None else enc_ratios
            dec_depths_raw = raw.get("decoder_depths")
            depths = _parse_depths(dec_depths_raw) if dec_depths_raw is not None else tuple(reversed(enc_depths))
            n_filters = int(raw.get("decoder_n_filters", 32))
        else:
            ratios = tuple(reversed(enc_ratios))
            depths = enc_depths
            n_filters = int(raw.get("encoder_n_filters", 32))
        return cls(
            channels=int(raw.get("channels", 1)),
            dimension=int(raw.get("vae_dim", 64)),
            n_filters=n_filters,
            ratios=ratios,
            depths=depths,
            is_decoder=is_decoder,
            causal=bool(raw.get("causal", True)),
            pad_mode=str(raw.get("pad_mode", "constant")),
            conv_norm=str(raw.get("conv_norm", "none")),
            conv_bias=bool(raw.get("conv_bias", True)),
            layernorm=str(raw.get("layernorm", "RMSNorm")),
            layernorm_eps=float(raw.get("layernorm_eps", 1e-5)),
            layernorm_elementwise_affine=bool(raw.get("layernorm_elementwise_affine", True)),
            mixer_layer=str(raw.get("mixer_layer", "depthwise_conv")),
            layer_scale_init_value=float(raw.get("layer_scale_init_value", 1e-6)),
            disable_last_norm=bool(raw.get("disable_last_norm", True)),
            trim_right_ratio=float(raw.get("trim_right_ratio", 1.0)),
            kernel_size=int(raw.get("kernel_size", 7)),
            last_kernel_size=int(raw.get("last_kernel_size", 7)),
        )


def compute_codec_state_shapes(cfg: VibeVoiceCodecConfig) -> list[list[int]]:
    """Compute exact ordered streaming convolution state shapes matching ``StreamingCodec.state_shapes``."""
    shapes: list[list[int]] = []
    num_stages = len(cfg.depths)
    if cfg.is_decoder:
        stem_out = cfg.n_filters * (2 ** (num_stages - 1))
        _, _, ctx = streaming_conv_spec(cfg.dimension, stem_out, cfg.kernel_size, 1, 1)
        shapes.append([1, cfg.dimension, ctx])
        for _ in range(cfg.depths[0]):
            groups = stem_out if cfg.mixer_layer == "depthwise_conv" else 1
            _, _, ctx = streaming_conv_spec(stem_out, stem_out, 7, 1, groups)
            shapes.append([1, stem_out, ctx])
        for idx, ratio in enumerate(cfg.ratios):
            in_ch = cfg.n_filters * (2 ** (num_stages - 1 - idx))
            out_ch = cfg.n_filters * (2 ** (num_stages - 2 - idx))
            kernel = ratio * 2
            ctx = math.ceil((kernel - ratio) / ratio)
            shapes.append([1, in_ch, ctx])
            for _ in range(cfg.depths[idx + 1]):
                groups = out_ch if cfg.mixer_layer == "depthwise_conv" else 1
                _, _, ctx = streaming_conv_spec(out_ch, out_ch, 7, 1, groups)
                shapes.append([1, out_ch, ctx])
        head_in = cfg.n_filters
        _, _, ctx = streaming_conv_spec(head_in, cfg.channels, cfg.last_kernel_size, 1, 1)
        shapes.append([1, head_in, ctx])
    else:
        stem_out = cfg.n_filters
        _, _, ctx = streaming_conv_spec(cfg.channels, stem_out, cfg.kernel_size, 1, 1)
        shapes.append([1, cfg.channels, ctx])
        for _ in range(cfg.depths[0]):
            groups = stem_out if cfg.mixer_layer == "depthwise_conv" else 1
            _, _, ctx = streaming_conv_spec(stem_out, stem_out, 7, 1, groups)
            shapes.append([1, stem_out, ctx])
        for idx, ratio in enumerate(cfg.ratios):
            in_ch = cfg.n_filters * (2**idx)
            out_ch = cfg.n_filters * (2 ** (idx + 1))
            _, _, ctx = streaming_conv_spec(in_ch, out_ch, ratio * 2, ratio, 1)
            shapes.append([1, in_ch, ctx])
            for _ in range(cfg.depths[idx + 1]):
                groups = out_ch if cfg.mixer_layer == "depthwise_conv" else 1
                _, _, ctx = streaming_conv_spec(out_ch, out_ch, 7, 1, groups)
                shapes.append([1, out_ch, ctx])
        head_in = cfg.n_filters * (2 ** (num_stages - 1))
        _, _, ctx = streaming_conv_spec(head_in, cfg.dimension, cfg.last_kernel_size, 1, 1)
        shapes.append([1, head_in, ctx])
    return shapes


@dataclass(frozen=True)
class VibeVoiceCraftConfig:
    """Structural configuration parsed from VibeVoice-1.5B config.json."""

    language: VibeVoiceLanguageConfig
    diffusion: VibeVoiceDiffusionConfig
    acoustic_encoder: VibeVoiceCodecConfig
    acoustic_decoder: VibeVoiceCodecConfig
    semantic_encoder: VibeVoiceCodecConfig
    acoustic_vae_dim: int
    semantic_vae_dim: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VibeVoiceCraftConfig:
        acoustic_raw = raw["acoustic_tokenizer_config"]
        semantic_raw = raw["semantic_tokenizer_config"]
        return cls(
            language=VibeVoiceLanguageConfig.from_dict(raw["decoder_config"]),
            diffusion=VibeVoiceDiffusionConfig.from_model_dict(raw),
            acoustic_encoder=VibeVoiceCodecConfig.from_dict(acoustic_raw, is_decoder=False),
            acoustic_decoder=VibeVoiceCodecConfig.from_dict(acoustic_raw, is_decoder=True),
            semantic_encoder=VibeVoiceCodecConfig.from_dict(semantic_raw, is_decoder=False),
            acoustic_vae_dim=int(acoustic_raw.get("vae_dim", raw.get("acoustic_vae_dim", 64))),
            semantic_vae_dim=int(semantic_raw.get("vae_dim", raw.get("semantic_vae_dim", 128))),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> VibeVoiceCraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)
