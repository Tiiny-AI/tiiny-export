"""Balance text Q/K channels before the packed Realtime key cache."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import torch

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_TEXT_PROJECTION = re.compile(r"(model\.language_model\.layers\.\d+\.self_attn\.)([qk])_proj\.(weight|bias)")


def text_key_scale(bias: torch.Tensor, target: float) -> torch.Tensor:
    """Return one exact power of two per KV head and rotary coordinate pair."""
    # The two halves rotate together. Scaling them independently changes the attention scores.
    peak = bias.float().abs().reshape(2, 2, 32).amax(dim=1)
    return (peak / target).clamp_min(1).log2().round().clamp_max(7).exp2().repeat(1, 2)


class RealtimeTextWeightResolver(CraftWeightResolver):
    """Apply reciprocal gains to the four text layers, including projection biases."""

    def __init__(self, model_dir: Path, registry: BindingRegistry, *, cache_dir: Path, key_target: float) -> None:
        super().__init__(model_dir, registry, cache_dir=cache_dir)
        self.key_target = key_target

    def source_fingerprint(self, name: str) -> str:
        source = super().source_fingerprint(name)
        match = _TEXT_PROJECTION.fullmatch(name)
        if not match:
            return source
        key = super().source_fingerprint(match[1] + "k_proj.bias")
        return hashlib.sha256(f"realtime_qk_v1:{self.key_target}:{source}:{key}".encode()).hexdigest()

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        if _TEXT_PROJECTION.fullmatch(name):
            return None
        return super().source_tensor_meta(name)

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        value = super()._read_tensor(name)
        match = _TEXT_PROJECTION.fullmatch(name)
        if value is None or not match:
            return value
        key_name = match[1] + "k_proj.bias"
        bias = value if name == key_name else super()._read_tensor(key_name)
        if bias is None:
            raise KeyError(key_name)
        scale = text_key_scale(bias, self.key_target)
        if match[2] == "q":
            scale = scale.repeat_interleave(value.shape[0] // scale.numel(), dim=0)
        else:
            scale = scale.reciprocal()
        factor = scale.reshape(-1, 1) if value.ndim == 2 else scale.flatten()
        return (value.float() * factor).to(value.dtype)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if not _TEXT_PROJECTION.fullmatch(name):
            return super()._read(name, cache=cache)
        value = self._read_tensor(name)
        if value is None:
            raise KeyError(name)
        return value.float().numpy()
