"""Resolve Qwen3-TTS rotary gains and the tokenizer's safe SnakeBeta parameters."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import torch

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_ALPHA_EXP_SUFFIX = ".snake_alpha_exp"
_BETA_SAFE_SUFFIX = ".snake_beta_safe"
_EPS = np.float32(1e-9)


_ROTARY_NORM = re.compile(r"(talker\.model\.layers\.\d+\.self_attn\.)([qk])_norm\.weight")
_KEY_TARGET = 4.0


class Qwen3TTSTalkerWeightResolver(CraftWeightResolver):
    """Limit outlier gains in the 8-bit key cache without changing the attention dot products."""

    def source_fingerprint(self, name: str) -> str:
        source = super().source_fingerprint(name)
        match = _ROTARY_NORM.fullmatch(name)
        if not match:
            return source
        key = super().source_fingerprint(match[1] + "k_norm.weight")
        return hashlib.sha256(f"qwen3_tts_qk_v1:{_KEY_TARGET}:{key}:{source}".encode()).hexdigest()

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        # The raw safetensors view does not include the reciprocal rotary scales.
        if _ROTARY_NORM.fullmatch(name):
            return None
        return super().source_tensor_meta(name)

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        tensor = super()._read_tensor(name)
        match = _ROTARY_NORM.fullmatch(name)
        if tensor is None or not match:
            return tensor
        key_name = match[1] + "k_norm.weight"
        key = tensor if name == key_name else super()._read_tensor(key_name)
        if key is None:
            raise KeyError(key_name)
        # Qwen3's RMSNorm gains are shared by all heads. Each RoPE pair needs a single factor.
        peak = key.float().abs().reshape(2, -1).amax(dim=0)
        powers = (peak / _KEY_TARGET).clamp_min(1).log2().round().clamp_max(6)
        scale = powers.exp2().repeat(2)
        factor = scale if match[2] == "q" else scale.reciprocal()
        return (tensor.float() * factor).to(tensor.dtype)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if not _ROTARY_NORM.fullmatch(name):
            return super()._read(name, cache=cache)
        value = self._read_tensor(name)
        if value is None:
            raise KeyError(name)
        return value.float().numpy()


class Qwen3TTSTokenizerWeightResolver(CraftWeightResolver):
    """Resolve Qwen3-TTS 12Hz tokenizer weights and precompute SnakeBeta constants."""

    def __init__(
        self,
        tokenizer_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(tokenizer_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if name.endswith(_ALPHA_EXP_SUFFIX) or name.endswith(_BETA_SAFE_SUFFIX):
            return None
        return super()._read_tensor(name)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if name.endswith(_ALPHA_EXP_SUFFIX):
            alpha_key = f"{name[: -len(_ALPHA_EXP_SUFFIX)]}.alpha"
            alpha = super()._read(alpha_key, cache=False).astype(np.float32, copy=False)
            exp_alpha = np.exp(alpha).reshape(1, -1, 1)
            return np.ascontiguousarray(exp_alpha.astype(np.float32))
        if name.endswith(_BETA_SAFE_SUFFIX):
            beta_key = f"{name[: -len(_BETA_SAFE_SUFFIX)]}.beta"
            beta = super()._read(beta_key, cache=False).astype(np.float32, copy=False)
            beta_safe = np.clip(np.exp(beta) + _EPS, np.float32(1.0 / 65504.0), np.float32(65504.0))
            return np.ascontiguousarray(beta_safe.reshape(1, -1, 1).astype(np.float32))
        return super()._read(name, cache=cache)

    def source_fingerprint(self, name: str) -> str:
        if name.endswith(_ALPHA_EXP_SUFFIX):
            base_fp = super().source_fingerprint(f"{name[: -len(_ALPHA_EXP_SUFFIX)]}.alpha")
            return hashlib.sha256(f"snake_alpha_exp:{base_fp}".encode()).hexdigest()
        if name.endswith(_BETA_SAFE_SUFFIX):
            base_fp = super().source_fingerprint(f"{name[: -len(_BETA_SAFE_SUFFIX)]}.beta")
            return hashlib.sha256(f"snake_beta_safe:{base_fp}".encode()).hexdigest()
        return super().source_fingerprint(name)
