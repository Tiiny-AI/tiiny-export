"""Separate general-exp and max-subtracted softmax lookup tables."""

from __future__ import annotations

import numpy as np

from ..backends.mlir import _lut as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._pack_exp_samples)
def _pack_exp_samples(cuts: np.ndarray, exp_scale: float = 1.0) -> Tensor: ...


def _exp_table() -> Tensor:
    """Mamba2/GDR default: cached v2 cuts and NewTable FP32 sampling."""
    return _pack_exp_samples(
        np.array(
            [
                -17.609375,
                -15.1484375,
                -7.984375,
                -4.640625,
                -2.265625,
                -0.265625,
                1.7333984375,
                3.708984375,
                7.10546875,
                10.9296875,
                11.0859375,
            ],
            dtype=np.float32,
        )
    )


def _mamba1_exp_table() -> Tensor:
    """Mamba1 frontend's FP64-sampled table with an exact exp(0) endpoint."""
    return _pack_exp_samples(
        np.array(
            [-65504, -17, -8, -4, -2, -1, -0.5, -0.25, -0.125, 0, 65504],
            dtype=np.float64,
        )
    )


def _softmax_exp_table(exp_scale: float = 1.0) -> Tensor:
    """Default softmax LUT: FP32 sample evaluation, then native FP16 payload.

    Cuts follow generate_softmax_xh2a_lut / FlashAttentionAttr. When
    exp_scale != 1.0, builds a scaled exp(exp_scale * x) table whose
    cuts and reciprocal interval widths remain exact and finite in FP16.
    """
    cuts = np.array(
        [
            -17.34375,
            -15.71875,
            -10.296875,
            -7.4140625,
            -5.0390625,
            -3.0390625,
            -1.0400390625,
            -0.039794921875,
            -0.008056640625,
            -0.000244140625,
            0.0,
        ],
        dtype=np.float32,
    )
    scale = float(exp_scale)
    if scale == 1.0:
        return _pack_exp_samples(cuts)
    if scale <= 0.0:
        raise ValueError(f"softmax exp_scale must be positive, got {scale}")
    scaled = (cuts / scale).astype(np.float32)
    min_widths = np.array([1, 32, 32, 32, 32, 32, 32, 32, 32, 1], dtype=np.float32) / 32768.0
    for i in range(9, -1, -1):
        if scaled[i + 1] - scaled[i] < min_widths[i]:
            scaled[i] = scaled[i + 1] - min_widths[i]
    scaled = scaled.astype(np.float16).astype(np.float32)
    return _pack_exp_samples(scaled, exp_scale=scale)


def _moe_silu_table() -> Tensor:
    """XH2 SiLU and QMoE default: v2 cached cuts and FP32 NewTable samples."""
    return _moe_table(lambda values: values / (1 + np.exp(-values)))


def _moe_gelu_tanh_table() -> Tensor:
    """GELU with the source model's tanh approximation."""
    return _moe_table(lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))))


def _moe_glu_oss_table() -> Tensor:
    """GPT-OSS GLU activation: x * sigmoid(1.702*x)."""
    return _moe_table(lambda values: values / (1 + np.exp(-1.702 * values)))


def _moe_relu2_table() -> Tensor:
    """Nemotron-H ReLU-squared activation: max(x, 0)^2."""
    return _moe_table(lambda values: np.minimum(np.maximum(values, 0.0) ** 2, 65504.0))


@operation(_mlir._moe_table)
def _moe_table(function: object) -> Tensor: ...
