"""Offline Conv2d + BatchNorm2d folding for PP-OCRv6 Craft weights."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np
import torch

from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


FUSED_WEIGHT_SUFFIX = ".fused.weight"
FUSED_BIAS_SUFFIX = ".fused.bias"


def fold_conv_bn(
    conv_weight: torch.Tensor,
    bn_weight: torch.Tensor,
    bn_bias: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm2d into preceding Conv2d weight and bias in FP32."""
    w = conv_weight.detach().to(torch.float32)
    gamma = bn_weight.detach().to(torch.float32)
    beta = bn_bias.detach().to(torch.float32)
    mean = running_mean.detach().to(torch.float32)
    var = running_var.detach().to(torch.float32)
    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    fused_weight = w * scale.reshape((-1, 1, 1, 1))
    fused_bias = beta - mean * scale
    return fused_weight, fused_bias


def fold_pp_ocrv6_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    eps: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """Produce a state dict with Conv+BN layers folded to *.fused.{weight,bias}."""
    folded: dict[str, torch.Tensor] = dict(state_dict)
    for key in list(state_dict):
        if not key.endswith(".convolution.weight"):
            continue
        prefix = key[: -len(".convolution.weight")]
        bn_w_key = f"{prefix}.normalization.weight"
        bn_b_key = f"{prefix}.normalization.bias"
        mean_key = f"{prefix}.normalization.running_mean"
        var_key = f"{prefix}.normalization.running_var"
        if not all(k in state_dict for k in (bn_w_key, bn_b_key, mean_key, var_key)):
            continue
        fw, fb = fold_conv_bn(
            state_dict[key],
            state_dict[bn_w_key],
            state_dict[bn_b_key],
            state_dict[mean_key],
            state_dict[var_key],
            eps=eps,
        )
        folded[f"{prefix}{FUSED_WEIGHT_SUFFIX}"] = fw
        folded[f"{prefix}{FUSED_BIAS_SUFFIX}"] = fb
    return folded


def _split_fused_key(checkpoint_key: str) -> tuple[str, str] | None:
    if checkpoint_key.endswith(FUSED_WEIGHT_SUFFIX):
        return checkpoint_key[: -len(FUSED_WEIGHT_SUFFIX)], "weight"
    if checkpoint_key.endswith(FUSED_BIAS_SUFFIX):
        return checkpoint_key[: -len(FUSED_BIAS_SUFFIX)], "bias"
    return None


class PPOCRv6WeightResolver(CraftWeightResolver):
    """Resolve virtual *.fused.{weight,bias} keys by folding Conv2d+BatchNorm2d offline."""

    bn_eps: float = 1e-5

    def _bn_source_keys(self, prefix: str) -> tuple[str, str, str, str, str]:
        return (
            f"{prefix}.convolution.weight",
            f"{prefix}.normalization.weight",
            f"{prefix}.normalization.bias",
            f"{prefix}.normalization.running_mean",
            f"{prefix}.normalization.running_var",
        )

    def source_fingerprint(self, checkpoint_key: str) -> str:
        split = _split_fused_key(checkpoint_key)
        if split is None:
            return super().source_fingerprint(checkpoint_key)
        prefix, part = split
        hasher = hashlib.sha256()
        hasher.update(f"conv_bn_fold:{part}:{self.bn_eps}:".encode())
        for key in self._bn_source_keys(prefix):
            hasher.update(super().source_fingerprint(key).encode())
            hasher.update(b":")
        return hasher.hexdigest()

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        if _split_fused_key(name) is not None:
            return None
        return super().source_tensor_meta(name)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        split = _split_fused_key(name)
        if split is None:
            return super()._read(name, cache=cache)
        if cache:
            with self._lock:
                cached = self._raw.get(name)
                if cached is not None:
                    return cached
        prefix, part = split
        conv_w, bn_w, bn_b, mean, var = (
            torch.from_numpy(np.array(super(PPOCRv6WeightResolver, self)._read(key, cache=cache), copy=True))
            for key in self._bn_source_keys(prefix)
        )
        fused_w, fused_b = fold_conv_bn(conv_w, bn_w, bn_b, mean, var, eps=self.bn_eps)
        value = np.ascontiguousarray((fused_w if part == "weight" else fused_b).numpy())
        if cache:
            with self._lock:
                self._raw[name] = value
        return value
