"""AudioVAE weight resolver handling audiovae.safetensors, weight_norm fusion, and SnakeBeta."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_WEIGHT_NORM_SUFFIX = ".weight_norm_fused"
_SNAKE_SAFE_SUFFIX = ".snake_beta_safe"


class VoxCPM2VAEWeightResolver(CraftWeightResolver):
    """Resolve VoxCPM2 AudioVAE tensors, fuse ``weight_norm``, and compute safe Snake1d inverse alpha."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._vae_safetensors = Path(model_dir) / "audiovae.safetensors"
        self._vae_pth = Path(model_dir) / "audiovae.pth"
        self._pth_cache: dict[str, torch.Tensor] | None = None
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        return {}

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        return self._vae_safetensors, name

    def _get_pth_state(self) -> dict[str, torch.Tensor]:
        if self._pth_cache is None:
            if not self._vae_pth.is_file():
                raise FileNotFoundError(
                    f"Missing AudioVAE checkpoint: {self._vae_safetensors} or {self._vae_pth}"
                )
            ckpt = torch.load(self._vae_pth, map_location="cpu", weights_only=True)
            self._pth_cache = ckpt.get("state_dict", ckpt)
        return self._pth_cache

    def _raw_array(self, name: str) -> np.ndarray:
        if self._vae_safetensors.is_file():
            return super()._read(name, cache=False)
        tensor = self._get_pth_state()[name]
        if tensor.dtype == torch.bfloat16:
            return np.ascontiguousarray(tensor.float().numpy())
        return np.ascontiguousarray(tensor.numpy())

    def _raw_exists(self, name: str) -> bool:
        if self._vae_safetensors.is_file():
            try:
                return self.source_tensor_meta(name) is not None
            except KeyError:
                return False
        return name in self._get_pth_state()

    @staticmethod
    def _compute_safe_beta(alpha: np.ndarray) -> np.ndarray:
        """Compute finite denominator whose reciprocal matches ``(alpha + 1e-9).reciprocal()`` in FP16."""
        denom = alpha.astype(np.float32, copy=False) + np.float32(1e-9)
        min_abs = np.float32(1.0 / 65504.0)
        sign = np.where(denom < 0, np.float32(-1.0), np.float32(1.0))
        safe_beta = np.where(np.abs(denom) < min_abs, sign * min_abs, denom)
        return np.ascontiguousarray(safe_beta.astype(np.float32))

    @staticmethod
    def _fuse_weight_norm(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
        """Replicate ``torch.nn.utils.weight_norm`` (``dim=0``) in FP32."""
        g = weight_g.astype(np.float32, copy=False)
        v = weight_v.astype(np.float32, copy=False)
        axes = tuple(range(1, v.ndim))
        norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
        return np.ascontiguousarray(v * (g / np.maximum(norm, np.float32(1e-12))))

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if (
            name.endswith(_WEIGHT_NORM_SUFFIX)
            or name.endswith(_SNAKE_SAFE_SUFFIX)
            or not self._vae_safetensors.is_file()
        ):
            return None
        return super()._read_tensor(name)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if name.endswith(_SNAKE_SAFE_SUFFIX):
            alpha_key = f"{name[: -len(_SNAKE_SAFE_SUFFIX)]}.alpha"
            return self._compute_safe_beta(self._raw_array(alpha_key))
        if name.endswith(_WEIGHT_NORM_SUFFIX):
            prefix = name[: -len(_WEIGHT_NORM_SUFFIX)]
            g_key, v_key = f"{prefix}.weight_g", f"{prefix}.weight_v"
            if self._raw_exists(g_key) and self._raw_exists(v_key):
                return self._fuse_weight_norm(self._raw_array(g_key), self._raw_array(v_key))
            return self._raw_array(f"{prefix}.weight")
        if self._vae_safetensors.is_file():
            return super()._read(name, cache=cache)
        return self._raw_array(name)

    def source_fingerprint(self, name: str) -> str:
        if name.endswith(_SNAKE_SAFE_SUFFIX):
            alpha_key = f"{name[: -len(_SNAKE_SAFE_SUFFIX)]}.alpha"
            fp = self._raw_fp(alpha_key)
            return hashlib.sha256(f"snake_beta_safe:{fp}".encode()).hexdigest()
        if name.endswith(_WEIGHT_NORM_SUFFIX):
            prefix = name[: -len(_WEIGHT_NORM_SUFFIX)]
            g_key, v_key = f"{prefix}.weight_g", f"{prefix}.weight_v"
            if self._raw_exists(g_key) and self._raw_exists(v_key):
                fp_g = self._raw_fp(g_key)
                fp_v = self._raw_fp(v_key)
                return hashlib.sha256(f"weight_norm_fused:{fp_g}:{fp_v}".encode()).hexdigest()
            return self._raw_fp(f"{prefix}.weight")
        return self._raw_fp(name)

    def _raw_fp(self, name: str) -> str:
        if self._vae_safetensors.is_file():
            return super().source_fingerprint(name)
        arr = self._raw_array(name)
        return hashlib.sha256(arr.tobytes()).hexdigest()
