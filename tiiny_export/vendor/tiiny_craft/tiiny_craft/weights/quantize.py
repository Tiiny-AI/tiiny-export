"""Offline logical SSFP quantization; physical layout and packing belong to tiiny_ir."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SSFPLinearPayload:
    """Unpacked logical operands for SSFPLinearWeights, produced after graph compilation."""

    mantissa: NDArray[np.int8]
    scale: NDArray[np.float16]
    bits: Literal[4, 5, 6, 7, 8]


def quantize_ssfp_linear(
    weight: NDArray[np.float16] | NDArray[np.float32],
    *,
    bits: Literal[4, 5, 6, 7, 8] = 4,
    align_co: int = 1,
) -> SSFPLinearPayload:
    """Quantize [Co,Ci] using xhquant's group-64 minmax / FP16-scale / RNE policy.

    Returns INT8 [Ci/64,64,aligned_Co] mantissas and FP16 [Ci/64,1,aligned_Co] scales.
    Requires Ci divisible by 64. When ``align_co > 1``, output channels are zero-padded
    offline to a multiple of ``align_co`` without altering any original channel's scale.
    Zero groups use scale=1 and mantissa=0. Underflowing scales use the smallest
    positive FP16 value only when it reconstructs the group exactly. Other
    unrepresentable groups are rejected. Input storage is never modified.
    """
    if type(bits) is not int or bits not in (4, 5, 6, 7, 8):
        raise ValueError("SSFP linear weights require 4 through 8 bits")
    if type(align_co) is not int or align_co <= 0:
        raise ValueError("align_co must be a positive integer")
    if not isinstance(weight, np.ndarray) or weight.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise TypeError("SSFP quantization requires an FP16/FP32 NumPy array")
    if weight.ndim != 2 or any(size <= 0 for size in weight.shape):
        raise ValueError("SSFP linear weights must have positive [Co,Ci] dimensions")
    channels, inputs = weight.shape
    if inputs % 64:
        raise ValueError("SSFP linear weights require Ci divisible by 64")
    aligned_channels = (channels + align_co - 1) // align_co * align_co
    from ._native_quantize import quantize_ssfp_linear_native

    native = quantize_ssfp_linear_native(weight, bits=bits, aligned_channels=aligned_channels)
    if native is not None:
        return SSFPLinearPayload(native[0], native[1], bits)
    return _quantize_ssfp_linear_numpy(weight, bits=bits, aligned_channels=aligned_channels)


def _quantize_ssfp_linear_numpy(
    weight: NDArray[np.float16] | NDArray[np.float32],
    *,
    bits: Literal[4, 5, 6, 7, 8],
    aligned_channels: int,
) -> SSFPLinearPayload:
    channels, inputs = weight.shape
    if not np.isfinite(weight).all():
        raise ValueError("SSFP linear weights must be finite")
    if aligned_channels != channels:
        padded = np.zeros((aligned_channels, inputs), dtype=np.float32)
        padded[:channels] = weight
        values = padded.reshape(aligned_channels, inputs // 64, 64)
    else:
        values = np.array(weight, dtype=np.float32, copy=True).reshape(channels, inputs // 64, 64)
    minimum, maximum = values.min(axis=2, keepdims=True), values.max(axis=2, keepdims=True)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    scale32 = np.maximum(np.maximum(minimum / qmin, 0), np.abs(maximum / qmax))
    zero = (minimum == 0) & (maximum == 0)
    with np.errstate(over="ignore", under="ignore"):
        scale = scale32.astype(np.float16)
    scale[zero] = 1
    underflow = scale[..., 0] == 0
    if np.any(underflow):
        quantum = np.nextafter(np.float16(0), np.float16(1))
        tiny = values[underflow]
        codes = np.clip(np.rint(tiny / np.float32(quantum)), qmin, qmax)
        # A valid FP16 subnormal group can retain every source value even when
        # minmax's rounded scale is zero. Do not silently flush FP32-only values.
        if not np.array_equal(codes * np.float32(quantum), tiny):
            raise ValueError("nonzero SSFP group scale must be positive and representable in FP16")
        scale[..., 0][underflow] = quantum
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("nonzero SSFP group scale must be positive and representable in FP16")
    np.divide(values, scale.astype(np.float32), out=values)
    np.rint(values, out=values)
    np.clip(values, qmin, qmax, out=values)
    return SSFPLinearPayload(
        np.ascontiguousarray(values.transpose(1, 2, 0), dtype=np.int8),
        np.ascontiguousarray(scale.transpose(1, 2, 0)),
        bits,
    )


@dataclass(frozen=True)
class SSFPConv2dPayload:
    """Logical SSFP Conv operands in Kh,Kw,channel-block order, before native packing."""

    mantissa: NDArray[np.int8]
    scale: NDArray[np.float16]
    bits: Literal[4, 5, 6, 7, 8]


def quantize_ssfp_conv2d(
    weight: NDArray[np.float16] | NDArray[np.float32], *, bits: Literal[4, 5, 6, 7, 8] = 4
) -> SSFPConv2dPayload:
    """Offline [Co,Ci/groups,Kh,Kw] quantization; one scale per 64 channels per kernel position.

    Reuses the Linear SSFP minmax/RNE policy. Input tails are zero-filled offline
    to complete each group; output channels retain their logical count. Does not
    load checkpoints, encode exponent payloads or produce physical device bytes.
    """
    if not isinstance(weight, np.ndarray) or weight.ndim != 4 or any(size <= 0 for size in weight.shape):
        raise ValueError("SSFP Conv weights must have positive [Co,Ci/groups,Kh,Kw] dimensions")
    co, ci, kh, kw = weight.shape
    aligned_co, aligned_ci = (co + 31) // 32 * 32, (ci + 63) // 64 * 64
    if (aligned_co, aligned_ci) != (co, ci):
        padded = np.zeros((aligned_co, aligned_ci, kh, kw), weight.dtype)
        padded[:co, :ci] = weight
        weight = padded
    rows = weight.transpose(0, 2, 3, 1).reshape(aligned_co * kh * kw, aligned_ci)
    payload = quantize_ssfp_linear(rows, bits=bits)
    mantissa = payload.mantissa.reshape(aligned_ci // 64, 64, aligned_co, kh, kw).transpose(3, 4, 0, 1, 2)[..., :co]
    scale = payload.scale.reshape(aligned_ci // 64, 1, aligned_co, kh, kw).transpose(3, 4, 0, 1, 2)[..., :co]
    return SSFPConv2dPayload(
        np.ascontiguousarray(mantissa.reshape(kh * kw * (aligned_ci // 64), 64, co)),
        np.ascontiguousarray(scale.reshape(kh * kw * (aligned_ci // 64), 1, co)),
        bits,
    )
