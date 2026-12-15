"""SDK-free configuration dataclasses for Fun-CosyVoice3 RL Craft export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..specs import (
    CONTEXT_LENGTH,
    FLOW_CACHE_LENGTH,
    FLOW_CHUNK_FRAMES,
    FLOW_LAYERS,
    FLOW_STEPS,
    HIFT_CHUNK,
    HIFT_LEFT_CONTEXT,
    HIFT_RIGHT_CONTEXT,
    HIFT_WINDOW,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def euler_schedule(num_steps: int = FLOW_STEPS) -> tuple[tuple[float, float], ...]:
    """Return ``((t_i, dt_i), ...)`` matching CosyVoice3's cosine-warped Euler schedule."""
    steps: list[tuple[float, float]] = []
    prev = 0.0
    n = int(num_steps)
    for i in range(1, n + 1):
        nxt = 1.0 - math.cos((i / n) * math.pi * 0.5)
        steps.append((prev, nxt - prev))
        prev = nxt
    return tuple(steps)


@dataclass(frozen=True)
class CosyVoice3LanguageCraftConfig:
    """Qwen2 RL speech LM architecture and vocabulary padding parameters."""

    vocab_size: int = 6761
    padded_vocab_size: int = 6784
    speech_vocab_size: int = 6561
    control_tokens: int = 200
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    head_dim: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    context_length: int = CONTEXT_LENGTH

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> CosyVoice3LanguageCraftConfig:
        root = Path(model_dir)
        cfg_path = root / "CosyVoice-BlankEN" / "config.json"
        if not cfg_path.is_file():
            return cls()
        raw = _load_json(cfg_path)
        hidden_size = int(raw.get("hidden_size", 896))
        num_heads = int(raw.get("num_attention_heads", 14))
        head_dim = int(raw.get("head_dim", hidden_size // num_heads))
        speech_vocab = int(raw.get("speech_vocab_size", 6561))
        ctrl_tokens = int(raw.get("control_tokens", 200))
        vocab_size = int(raw.get("speech_lm_vocab_size", speech_vocab + ctrl_tokens))
        padded_vocab_size = ((vocab_size + 63) // 64) * 64
        return cls(
            vocab_size=vocab_size,
            padded_vocab_size=padded_vocab_size,
            speech_vocab_size=speech_vocab,
            control_tokens=ctrl_tokens,
            hidden_size=hidden_size,
            intermediate_size=int(raw.get("intermediate_size", 4864)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 24)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
        )


@dataclass(frozen=True)
class CosyVoice3FlowCraftConfig:
    """10-step CFG/Euler cached chunk-causal Flow DiT configuration."""

    dim: int = 1024
    depth: int = FLOW_LAYERS
    heads: int = 16
    dim_head: int = 64
    ff_mult: int = 2
    mel_dim: int = 80
    mu_dim: int = 80
    spk_dim: int = 80
    conv_kernel_size: int = 31
    conv_groups: int = 16
    time_freq_dim: int = 256
    num_steps: int = FLOW_STEPS
    cfg_rate: float = 0.7
    cache_length: int = FLOW_CACHE_LENGTH
    chunk_frames: int = FLOW_CHUNK_FRAMES
    attn_qk_scale: float = 64.0

    @property
    def conv_history(self) -> int:
        return self.conv_kernel_size - 1

    @property
    def inner_dim(self) -> int:
        return self.heads * self.dim_head

    @property
    def proj_in_dim(self) -> int:
        return self.mel_dim * 2 + self.mu_dim + self.spk_dim

    @property
    def ff_inner_dim(self) -> int:
        return int(self.dim * self.ff_mult)

    @classmethod
    def from_override(cls, raw: dict[str, Any] | None) -> CosyVoice3FlowCraftConfig:
        if not raw:
            return cls()
        return cls(
            dim=int(raw.get("dim", 1024)),
            depth=int(raw.get("depth", FLOW_LAYERS)),
            heads=int(raw.get("heads", 16)),
            dim_head=int(raw.get("dim_head", 64)),
            ff_mult=int(raw.get("ff_mult", 2)),
            mel_dim=int(raw.get("mel_dim", 80)),
            mu_dim=int(raw.get("mu_dim", 80)),
            spk_dim=int(raw.get("spk_dim", 80)),
            conv_kernel_size=int(raw.get("conv_kernel_size", 31)),
            conv_groups=int(raw.get("conv_groups", 16)),
            time_freq_dim=int(raw.get("time_freq_dim", 256)),
            num_steps=int(raw.get("num_steps", FLOW_STEPS)),
            cfg_rate=float(raw.get("cfg_rate", 0.7)),
            cache_length=int(raw.get("cache_length", FLOW_CACHE_LENGTH)),
            chunk_frames=int(raw.get("chunk_frames", FLOW_CHUNK_FRAMES)),
        )


@dataclass(frozen=True)
class CosyVoice3HiFTCraftConfig:
    """Causal HiFT vocoder convolutional core configuration."""

    in_channels: int = 80
    base_channels: int = 512
    upsample_rates: tuple[int, ...] = (8, 5, 3)
    upsample_kernel_sizes: tuple[int, ...] = (16, 11, 7)
    istft_n_fft: int = 16
    istft_hop_len: int = 4
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    source_resblock_kernel_sizes: tuple[int, ...] = (7, 7, 11)
    source_resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    lrelu_slope: float = 0.1
    conv_pre_look_right: int = 4
    window_frames: int = HIFT_WINDOW
    chunk_frames: int = HIFT_CHUNK
    left_context_frames: int = HIFT_LEFT_CONTEXT
    right_context_frames: int = HIFT_RIGHT_CONTEXT

    @property
    def source_channels(self) -> int:
        return self.istft_n_fft + 2

    @property
    def upsample_factor(self) -> int:
        return math.prod(self.upsample_rates)

    @classmethod
    def from_override(cls, raw: dict[str, Any] | None) -> CosyVoice3HiFTCraftConfig:
        if not raw:
            return cls()
        return cls(
            in_channels=int(raw.get("in_channels", 80)),
            base_channels=int(raw.get("base_channels", 512)),
            upsample_rates=tuple(int(v) for v in raw.get("upsample_rates", (8, 5, 3))),
            upsample_kernel_sizes=tuple(int(v) for v in raw.get("upsample_kernel_sizes", (16, 11, 7))),
            istft_n_fft=int(raw.get("istft_n_fft", 16)),
            istft_hop_len=int(raw.get("istft_hop_len", 4)),
            resblock_kernel_sizes=tuple(int(v) for v in raw.get("resblock_kernel_sizes", (3, 7, 11))),
            resblock_dilation_sizes=tuple(
                tuple(int(d) for d in group)
                for group in raw.get("resblock_dilation_sizes", ((1, 3, 5), (1, 3, 5), (1, 3, 5)))
            ),
            source_resblock_kernel_sizes=tuple(int(v) for v in raw.get("source_resblock_kernel_sizes", (7, 7, 11))),
            source_resblock_dilation_sizes=tuple(
                tuple(int(d) for d in group)
                for group in raw.get("source_resblock_dilation_sizes", ((1, 3, 5), (1, 3, 5), (1, 3, 5)))
            ),
            lrelu_slope=float(raw.get("lrelu_slope", 0.1)),
            conv_pre_look_right=int(raw.get("conv_pre_look_right", 4)),
            window_frames=int(raw.get("window_frames", HIFT_WINDOW)),
        )


@dataclass(frozen=True)
class CosyVoice3CraftConfig:
    """Aggregated CosyVoice3 RL Craft configuration."""

    language: CosyVoice3LanguageCraftConfig
    flow: CosyVoice3FlowCraftConfig
    hift: CosyVoice3HiFTCraftConfig

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> CosyVoice3CraftConfig:
        root = Path(model_dir)
        override_path = root / "cosyvoice3_craft_override.json"
        override = _load_json(override_path) if override_path.is_file() else {}
        return cls(
            language=CosyVoice3LanguageCraftConfig.from_model_dir(root),
            flow=CosyVoice3FlowCraftConfig.from_override(override.get("flow")),
            hift=CosyVoice3HiFTCraftConfig.from_override(override.get("hift")),
        )
