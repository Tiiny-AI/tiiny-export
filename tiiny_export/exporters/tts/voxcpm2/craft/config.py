"""SDK-free configuration dataclasses and streaming AudioVAE geometry for VoxCPM2 Craft."""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VoxCPM2RopeScalingConfig:
    """LongRoPE frequency scaling configuration."""

    long_factor: tuple[float, ...]
    short_factor: tuple[float, ...]
    original_max_position_embeddings: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoxCPM2RopeScalingConfig:
        return cls(
            long_factor=tuple(float(v) for v in raw["long_factor"]),
            short_factor=tuple(float(v) for v in raw["short_factor"]),
            original_max_position_embeddings=int(raw["original_max_position_embeddings"]),
        )


@dataclass(frozen=True)
class VoxCPM2MiniCPMConfig:
    """Architecture parameters for MiniCPM4 backbones (base_lm, residual_lm, feat_encoder, dit)."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocab_size: int
    use_mup: bool
    scale_depth: float
    kv_channels: int | None
    no_rope: bool
    rope_scaling: VoxCPM2RopeScalingConfig

    @property
    def head_dim(self) -> int:
        if self.kv_channels is not None:
            return self.kv_channels
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def mup_residual_scale(self) -> float:
        if not self.use_mup:
            return 1.0
        return float(self.scale_depth) / math.sqrt(self.num_hidden_layers)

    def __post_init__(self) -> None:
        positive = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.max_position_embeddings,
        )
        if min(positive) <= 0:
            raise ValueError("VoxCPM2 MiniCPM dimensions and layer counts must be positive")
        if self.kv_channels is None and self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must divide evenly by num_attention_heads when kv_channels is None")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for LongRoPE")
        if len(self.rope_scaling.long_factor) != self.head_dim // 2:
            raise ValueError("rope_scaling.long_factor length must equal head_dim // 2")
        if len(self.rope_scaling.short_factor) != self.head_dim // 2:
            raise ValueError("rope_scaling.short_factor length must equal head_dim // 2")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoxCPM2MiniCPMConfig:
        kv_ch = raw.get("kv_channels")
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            vocab_size=int(raw.get("vocab_size", 0)),
            use_mup=bool(raw.get("use_mup", True)),
            scale_depth=float(raw["scale_depth"]),
            kv_channels=int(kv_ch) if kv_ch is not None else None,
            no_rope=bool(raw.get("no_rope", False)),
            rope_scaling=VoxCPM2RopeScalingConfig.from_dict(raw["rope_scaling"]),
        )


@dataclass(frozen=True)
class VoxCPM2AudioVAEConfig:
    """Architecture parameters for VoxCPM2 stateful CausalEncoder and CausalDecoder."""

    encoder_dim: int
    encoder_rates: tuple[int, ...]
    latent_dim: int
    decoder_dim: int
    decoder_rates: tuple[int, ...]
    depthwise: bool
    sample_rate: int
    out_sample_rate: int
    use_noise_block: bool
    sr_bin_boundaries: tuple[int, ...] | None
    cond_type: str
    cond_dim: int
    cond_out_layer: bool

    @property
    def chunk_size(self) -> int:
        return math.prod(self.encoder_rates)

    @property
    def decode_chunk_size(self) -> int:
        return math.prod(self.decoder_rates)

    @property
    def encoder_out_dim(self) -> int:
        return self.encoder_dim * (2 ** len(self.encoder_rates))

    @property
    def sr_bucket_index(self) -> int:
        if self.sr_bin_boundaries is None:
            raise ValueError("sr_bin_boundaries is None")
        # Matches torch.bucketize(out_sample_rate, sr_bin_boundaries, right=False)
        return bisect.bisect_left(self.sr_bin_boundaries, self.out_sample_rate)

    def __post_init__(self) -> None:
        if min(self.encoder_dim, self.latent_dim, self.decoder_dim, self.sample_rate, self.out_sample_rate) <= 0:
            raise ValueError("AudioVAE dimensions and sample rates must be positive")
        if not self.encoder_rates or any(r <= 0 for r in self.encoder_rates):
            raise ValueError("encoder_rates must be non-empty positive integers")
        if not self.decoder_rates or any(r <= 0 for r in self.decoder_rates):
            raise ValueError("decoder_rates must be non-empty positive integers")
        if self.use_noise_block:
            raise ValueError("Stateful Craft AudioVAE decoder does not support use_noise_block=True")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> VoxCPM2AudioVAEConfig:
        src = raw or {}
        boundaries_raw = src.get("sr_bin_boundaries", (20000, 30000, 40000))
        return cls(
            encoder_dim=int(src.get("encoder_dim", 128)),
            encoder_rates=tuple(int(v) for v in src.get("encoder_rates", (2, 5, 8, 8))),
            latent_dim=int(src.get("latent_dim", 64)),
            decoder_dim=int(src.get("decoder_dim", 2048)),
            decoder_rates=tuple(int(v) for v in src.get("decoder_rates", (8, 6, 5, 2, 2, 2))),
            depthwise=bool(src.get("depthwise", True)),
            sample_rate=int(src.get("sample_rate", 16000)),
            out_sample_rate=int(src.get("out_sample_rate", 48000)),
            use_noise_block=bool(src.get("use_noise_block", False)),
            sr_bin_boundaries=tuple(int(v) for v in boundaries_raw) if boundaries_raw is not None else None,
            cond_type=str(src.get("cond_type", "scale_bias")),
            cond_dim=int(src.get("cond_dim", 128)),
            cond_out_layer=bool(src.get("cond_out_layer", False)),
        )


@dataclass(frozen=True)
class VoxCPM2VAEStateSlice:
    """One causal convolution slice inside the packed flat ``state_0`` tensor."""

    name: str
    offset: int
    numel: int
    shape: tuple[int, int, int]


def compute_vae_encoder_state_specs(cfg: VoxCPM2AudioVAEConfig) -> list[VoxCPM2VAEStateSlice]:
    """Return ordered state slices matching ``XHAudioVAEEncoder`` flat state packing."""
    specs: list[VoxCPM2VAEStateSlice] = []
    offset = 0

    def push(name: str, channels: int, length: int) -> None:
        nonlocal offset
        numel = int(channels) * int(length)
        specs.append(VoxCPM2VAEStateSlice(name=name, offset=offset, numel=numel, shape=(1, int(channels), int(length))))
        offset += numel

    d_model = cfg.encoder_dim
    push("block.0", 1, 6)
    for idx, stride in enumerate(cfg.encoder_rates):
        block_prefix = f"block.{idx + 1}.block"
        for unit_idx, dilation in enumerate((1, 3, 9)):
            push(f"{block_prefix}.{unit_idx}.block.1", d_model, 6 * dilation)
        pad = 2 * math.ceil(stride / 2) - (stride % 2)
        if pad > 0:
            push(f"{block_prefix}.4", d_model, pad)
        d_model *= 2
    push("fc_mu", d_model, 2)
    return specs


def compute_vae_decoder_state_specs(cfg: VoxCPM2AudioVAEConfig) -> list[VoxCPM2VAEStateSlice]:
    """Return ordered state slices matching ``XHAudioVAEStreamDecoder`` flat state packing."""
    specs: list[VoxCPM2VAEStateSlice] = []
    offset = 0

    def push(name: str, channels: int, length: int) -> None:
        nonlocal offset
        numel = int(channels) * int(length)
        specs.append(VoxCPM2VAEStateSlice(name=name, offset=offset, numel=numel, shape=(1, int(channels), int(length))))
        offset += numel

    push("model.0", cfg.latent_dim, 6)
    block_start = 2 if cfg.depthwise else 1
    out_dim = cfg.decoder_dim
    for idx, stride in enumerate(cfg.decoder_rates):
        in_dim = cfg.decoder_dim // (2**idx)
        out_dim = cfg.decoder_dim // (2 ** (idx + 1))
        ctx = (2 * stride - 1) // stride
        if ctx > 0:
            push(f"model.{block_start + idx}.block.1", in_dim, ctx)
        for unit_idx, dilation in enumerate((1, 3, 9)):
            push(f"model.{block_start + idx}.block.{2 + unit_idx}.block.1", out_dim, 6 * dilation)
    final_idx = block_start + len(cfg.decoder_rates) + 1
    push(f"model.{final_idx}", out_dim, 6)
    return specs


@dataclass(frozen=True)
class VoxCPM2CraftConfig:
    """Full structural configuration parsed from VoxCPM2 config.json."""

    base_lm: VoxCPM2MiniCPMConfig
    residual_lm: VoxCPM2MiniCPMConfig
    feat_encoder: VoxCPM2MiniCPMConfig
    dit: VoxCPM2MiniCPMConfig
    audio_vae: VoxCPM2AudioVAEConfig
    patch_size: int
    feat_dim: int
    fsq_latent_dim: int
    fsq_scale: int
    dit_mean_mode: bool

    def __post_init__(self) -> None:
        if min(self.patch_size, self.feat_dim, self.fsq_latent_dim, self.fsq_scale) <= 0:
            raise ValueError("VoxCPM2 patch_size, feat_dim, fsq_latent_dim, fsq_scale must be positive")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoxCPM2CraftConfig:
        lm_raw = dict(raw["lm_config"])
        base_lm = VoxCPM2MiniCPMConfig.from_dict(lm_raw)

        res_raw = dict(
            lm_raw,
            num_hidden_layers=int(raw.get("residual_lm_num_layers", 8)),
            vocab_size=0,
            no_rope=bool(raw.get("residual_lm_no_rope", False)),
        )
        enc_cfg_raw = raw["encoder_config"]
        enc_raw = dict(
            lm_raw,
            hidden_size=int(enc_cfg_raw["hidden_dim"]),
            intermediate_size=int(enc_cfg_raw["ffn_dim"]),
            num_attention_heads=int(enc_cfg_raw["num_heads"]),
            num_hidden_layers=int(enc_cfg_raw["num_layers"]),
            kv_channels=enc_cfg_raw.get("kv_channels"),
            vocab_size=0,
        )
        dit_cfg_raw = raw["dit_config"]
        dit_raw = dict(
            lm_raw,
            hidden_size=int(dit_cfg_raw["hidden_dim"]),
            intermediate_size=int(dit_cfg_raw["ffn_dim"]),
            num_attention_heads=int(dit_cfg_raw["num_heads"]),
            num_hidden_layers=int(dit_cfg_raw["num_layers"]),
            kv_channels=dit_cfg_raw.get("kv_channels"),
            vocab_size=0,
        )
        return cls(
            base_lm=base_lm,
            residual_lm=VoxCPM2MiniCPMConfig.from_dict(res_raw),
            feat_encoder=VoxCPM2MiniCPMConfig.from_dict(enc_raw),
            dit=VoxCPM2MiniCPMConfig.from_dict(dit_raw),
            audio_vae=VoxCPM2AudioVAEConfig.from_dict(raw.get("audio_vae_config")),
            patch_size=int(raw.get("patch_size", 4)),
            feat_dim=int(raw.get("feat_dim", 64)),
            fsq_latent_dim=int(raw.get("scalar_quantization_latent_dim", 512)),
            fsq_scale=int(raw.get("scalar_quantization_scale", 9)),
            dit_mean_mode=bool(dit_cfg_raw.get("dit_mean_mode", False)),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> VoxCPM2CraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)
