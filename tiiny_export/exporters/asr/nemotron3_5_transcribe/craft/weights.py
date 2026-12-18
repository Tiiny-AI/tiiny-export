"""Checkpoint weight resolver for Nemotron-3.5-Transcribe Craft graphs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import CraftWeightResolver


NEMOTRON_SYNTH_PREFIX = "__nemotron__|"


def channel_permutation(dim: int, rotary_dim: int) -> np.ndarray:
    half, rhalf = dim // 2, rotary_dim // 2
    return np.concatenate(
        (
            np.arange(rhalf, dtype=np.int64),
            np.arange(rotary_dim, rotary_dim + half - rhalf, dtype=np.int64),
            np.arange(rhalf, rotary_dim, dtype=np.int64),
            np.arange(rotary_dim + half - rhalf, dim, dtype=np.int64),
        )
    )


def padded_channel_indices(dim: int, rotary_dim: int, padded: int) -> np.ndarray:
    half, rhalf = padded // 2, rotary_dim // 2
    tail_half = (dim - rotary_dim) // 2
    indices = np.full((padded,), -1, dtype=np.int64)
    indices[:rhalf] = np.arange(rhalf, dtype=np.int64)
    indices[rhalf : rhalf + tail_half] = np.arange(rotary_dim, rotary_dim + tail_half, dtype=np.int64)
    indices[half : half + rhalf] = np.arange(rhalf, rotary_dim, dtype=np.int64)
    indices[half + rhalf : half + rhalf + tail_half] = np.arange(rotary_dim + tail_half, dim, dtype=np.int64)
    return indices


class NemotronTranscribeWeightResolver(CraftWeightResolver):
    """Resolve Nemotron-3.5-Transcribe safetensors weights with RoPE/padding/transpose transforms."""

    def __init__(
        self, model_dir: str | Path, registry: BindingRegistry, *, cache_dir: str | Path | None = None
    ) -> None:
        super().__init__(model_dir, registry, cache_dir=cache_dir)

    def source_fingerprint(self, tensor_name: str) -> Any:
        if NEMOTRON_SYNTH_PREFIX not in tensor_name:
            return super().source_fingerprint(tensor_name)
        layer_prefix, rest = tensor_name.split(NEMOTRON_SYNTH_PREFIX, 1)
        parts = rest.split("|")
        real_key = f"{layer_prefix}{parts[1]}" if layer_prefix else parts[1]
        return ("nemotron_synth", tensor_name, super().source_fingerprint(real_key))

    def _raw_fp32(self, key: str) -> np.ndarray:
        return np.asarray(super()._read(key, cache=False), dtype=np.float32)

    def _read(self, source_name: str, *, cache: bool = True) -> np.ndarray:
        if NEMOTRON_SYNTH_PREFIX not in source_name:
            return super()._read(source_name, cache=cache)

        layer_prefix, rest = source_name.split(NEMOTRON_SYNTH_PREFIX, 1)
        parts = rest.split("|")
        kind = parts[0]
        if len(parts) > 1 and layer_prefix:
            parts[1] = f"{layer_prefix}{parts[1]}" 

        if kind == "qkv_perm":
            # __nemotron__|qkv_perm|<key>|<part:0|1|2>|<heads>|<dim>|<rotary_dim>
            key, part_s, heads_s, dim_s, rotary_s = parts[1:6]
            part, heads, dim, rotary = int(part_s), int(heads_s), int(dim_s), int(rotary_s)
            hidden = heads * dim
            w = self._raw_fp32(key)  # (3 * hidden, hidden)
            block = w[part * hidden : (part + 1) * hidden]
            if part in (0, 1):
                perm = channel_permutation(dim, rotary)
                rows = (np.arange(heads, dtype=np.int64)[:, None] * dim + perm[None, :]).reshape(-1)
                block = block[rows]
            return (np.ascontiguousarray(block))

        if kind == "norm_perm":
            # __nemotron__|norm_perm|<key>|<dim>|<rotary_dim>
            key, dim_s, rotary_s = parts[1:4]
            perm = channel_permutation(int(dim_s), int(rotary_s))
            w = self._raw_fp32(key)[perm]
            return (np.ascontiguousarray(w))

        if kind == "qkv_pad":
            # __nemotron__|qkv_pad|<key>|<part:0|1|2>|<heads>|<dim>|<rotary_dim>|<padded>
            key, part_s, heads_s, dim_s, rotary_s, padded_s = parts[1:7]
            part, heads, dim, rotary, padded = int(part_s), int(heads_s), int(dim_s), int(rotary_s), int(padded_s)
            hidden = heads * dim
            width = heads * padded
            indices = padded_channel_indices(dim, rotary, padded)
            valid = indices >= 0
            rows = (np.arange(heads, dtype=np.int64)[:, None] * dim + np.maximum(indices, 0)[None, :]).reshape(-1)
            valid_rows = np.tile(valid, heads)
            w = self._raw_fp32(key)
            block = w[part * hidden : (part + 1) * hidden][rows].copy()
            block[~valid_rows] = 0.0
            return (np.ascontiguousarray(block))

        if kind == "out_pad":
            # __nemotron__|out_pad|<key>|<heads>|<dim>|<rotary_dim>|<padded>
            key, heads_s, dim_s, rotary_s, padded_s = parts[1:6]
            heads, dim, rotary, padded = int(heads_s), int(dim_s), int(rotary_s), int(padded_s)
            indices = padded_channel_indices(dim, rotary, padded)
            valid = indices >= 0
            cols = (np.arange(heads, dtype=np.int64)[:, None] * dim + np.maximum(indices, 0)[None, :]).reshape(-1)
            valid_cols = np.tile(valid, heads)
            w = self._raw_fp32(key)  # (hidden, hidden)
            out = w[:, cols].copy()
            out[:, ~valid_cols] = 0.0
            return (np.ascontiguousarray(out))

        if kind == "norm_pad_w":
            # __nemotron__|norm_pad_w|<key>|<dim>|<rotary_dim>|<padded>
            key, dim_s, rotary_s, padded_s = parts[1:5]
            dim, rotary, padded = int(dim_s), int(rotary_s), int(padded_s)
            indices = padded_channel_indices(dim, rotary, padded)
            valid = indices >= 0
            src = self._raw_fp32(key)
            out = np.zeros((padded,), dtype=np.float32)
            out[valid] = src[indices[valid]] * math.sqrt(dim / padded)
            return (out)

        if kind == "norm_pad_b":
            # __nemotron__|norm_pad_b|<key>|<dim>|<rotary_dim>|<padded>
            key, dim_s, rotary_s, padded_s = parts[1:5]
            dim, rotary, padded = int(dim_s), int(rotary_s), int(padded_s)
            indices = padded_channel_indices(dim, rotary, padded)
            valid = indices >= 0
            src = self._raw_fp32(key)
            out = np.zeros((padded,), dtype=np.float32)
            out[valid] = src[indices[valid]]
            return (out)

        if kind == "upsample_w":
            # __nemotron__|upsample_w|<key>|<width>|<factor>
            key, width_s, factor_s = parts[1:4]
            width, factor = int(width_s), int(factor_s)
            w = self._raw_fp32(key)  # (width, width, factor)
            out = np.transpose(w, (2, 1, 0)).reshape(factor * width, width)
            return (np.ascontiguousarray(out))

        if kind == "upsample_b":
            # __nemotron__|upsample_b|<key>|<factor>
            key, factor_s = parts[1:3]
            factor = int(factor_s)
            b = self._raw_fp32(key)
            return (np.ascontiguousarray(np.tile(b, factor)))

        if kind == "cls_w":
            # __nemotron__|cls_w|<key>|<vocab>|<padded_vocab>
            key, vocab_s, padded_s = parts[1:4]
            vocab, padded = int(vocab_s), int(padded_s)
            w = self._raw_fp32(key).squeeze(-1)  # (vocab, hidden)
            out = np.zeros((padded, w.shape[1]), dtype=np.float32)
            out[:vocab] = w
            return (out)

        if kind == "cls_b":
            # __nemotron__|cls_b|<key>|<vocab>|<padded_vocab>
            key, vocab_s, padded_s = parts[1:4]
            vocab, padded = int(vocab_s), int(padded_s)
            b = self._raw_fp32(key)
            out = np.zeros((padded,), dtype=np.float32)
            out[:vocab] = b
            return (out)

        if kind == "scalar_f16":
            # __nemotron__|scalar_f16|<key>
            val = self._raw_fp32(parts[1]).reshape(1)
            return (np.ascontiguousarray(val))

        raise KeyError(f"Unknown Nemotron synthetic weight key: {source_name}")
