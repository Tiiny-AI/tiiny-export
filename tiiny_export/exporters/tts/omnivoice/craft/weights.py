"""Streaming safetensors weight resolver for OmniVoice Craft codec components."""

from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_SNAKE_SAFE_SUFFIX = ".snake_beta_safe"
_RVQ_WEIGHT = "craft.omnivoice.rvq_fc2.weight"
_RVQ_BIAS = "craft.omnivoice.rvq_fc2.bias"


class OmniVoiceCodecWeightResolver(CraftWeightResolver):
    """Resolve the RVQ projection and finite Snake1d inverse-alpha parameters."""

    def __init__(
        self,
        audio_tokenizer_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
        num_quantizers: int = 8,
    ) -> None:
        super().__init__(Path(audio_tokenizer_dir), registry, cache_size=cache_size, cache_dir=cache_dir)
        self._rvq_sources = tuple(f"quantizer.quantizers.{i}.project_out" for i in range(num_quantizers))

    @cached_property
    def _rvq_projection(self) -> dict[str, torch.Tensor]:
        # fc2(sum(W_i x_i + b_i)) needs one projection after concatenating the input codebooks.
        read_tensor = super()._read_tensor

        def matrix(key: str) -> torch.Tensor:
            value = read_tensor(key)
            if value is None:
                raise KeyError(key)
            return value.double()

        fc2 = matrix("fc2.weight")
        weights = torch.cat([matrix(key + ".weight") for key in self._rvq_sources], dim=1)
        bias = sum(matrix(key + ".bias") for key in self._rvq_sources)
        return {
            _RVQ_WEIGHT: (fc2 @ weights).float(),
            _RVQ_BIAS: (matrix("fc2.bias") + fc2 @ bias).float(),
        }

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if name in (_RVQ_WEIGHT, _RVQ_BIAS):
            return self._rvq_projection[name]
        return super()._read_tensor(name)

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        if name in (_RVQ_WEIGHT, _RVQ_BIAS):
            return None
        return super().source_tensor_meta(name)

    @staticmethod
    def _snake_alpha_source(name: str) -> str | None:
        if not name.endswith(_SNAKE_SAFE_SUFFIX):
            return None
        return f"{name[: -len(_SNAKE_SAFE_SUFFIX)]}.alpha"

    @staticmethod
    def _compute_safe_beta(alpha: np.ndarray) -> np.ndarray:
        """Compute finite Snake denominator whose reciprocal equals clamp(1/(alpha+1e-9), -65504, 65504)."""
        denom = alpha.astype(np.float32, copy=False) + np.float32(1e-9)
        min_abs = np.float32(1.0 / 65504.0)
        sign = np.where(denom < 0, np.float32(-1.0), np.float32(1.0))
        safe_beta = np.where(np.abs(denom) < min_abs, sign * min_abs, denom)
        return np.ascontiguousarray(safe_beta.astype(np.float32))

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if name in (_RVQ_WEIGHT, _RVQ_BIAS):
            return self._rvq_projection[name].numpy()
        alpha_key = self._snake_alpha_source(name)
        if alpha_key is not None:
            alpha = super()._read(alpha_key, cache=False)
            return self._compute_safe_beta(alpha)
        return super()._read(name, cache=cache)

    def source_fingerprint(self, name: str) -> str:
        if name in (_RVQ_WEIGHT, _RVQ_BIAS):
            fingerprint = super().source_fingerprint
            suffix = ".weight" if name == _RVQ_WEIGHT else ".bias"
            sources = [fingerprint("fc2.weight")]
            if name == _RVQ_BIAS:
                sources.append(fingerprint("fc2.bias"))
            sources.extend(fingerprint(key + suffix) for key in self._rvq_sources)
            return hashlib.sha256(f"omnivoice_rvq_v1:{name}:{sources}".encode()).hexdigest()
        alpha_key = self._snake_alpha_source(name)
        if alpha_key is not None:
            return hashlib.sha256(f"snake_beta_safe:{super().source_fingerprint(alpha_key)}".encode()).hexdigest()
        return super().source_fingerprint(name)
