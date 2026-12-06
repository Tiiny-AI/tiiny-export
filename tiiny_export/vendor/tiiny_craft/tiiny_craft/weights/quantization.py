"""Common SSFP weight quantization metadata and offline payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .quantize import quantize_ssfp_conv2d, quantize_ssfp_linear


@dataclass(frozen=True)
class QuantizedPayload:
    """Logical SSFP operands shared by Linear, Conv and expert projections."""

    mantissa: NDArray[np.int8]
    scale: NDArray[np.float16]
    bits: Literal[4, 5, 6, 7, 8]


@dataclass(frozen=True)
class SEFPPayload:
    """Logical SEFP operands: shared-exponent mantissa plus signed exponent."""

    mantissa: NDArray[np.int8]
    exponent: NDArray[np.int8]
    bits: Literal[8] = 8


class SSFPQuantizer:
    """Turn one logical FP16 weight into the common SSFP operand pair."""

    def __init__(self, bits: Literal[4, 5, 6, 7, 8] = 4, kind: str = "linear") -> None:
        if type(bits) is not int or bits not in (4, 5, 6, 7, 8):
            raise ValueError("SSFP quantization requires 4 through 8 bits")
        if kind not in ("linear", "conv2d", "conv_transpose2d", "experts"):
            raise ValueError(f"unsupported SSFP weight kind {kind!r}")
        self.bits = bits
        self.kind = kind

    def quantize(self, value: NDArray[np.float16] | NDArray[np.float32]) -> QuantizedPayload:
        if self.kind == "linear":
            if value.ndim != 2:
                raise ValueError("linear SSFP quantization expects [Co, Ci]")
            payload = quantize_ssfp_linear(value, bits=self.bits, align_co=32)
            return QuantizedPayload(payload.mantissa, payload.scale, payload.bits)
        if self.kind == "conv2d":
            if value.ndim != 4:
                raise ValueError("Conv2d SSFP quantization expects [Co, Ci/groups, Kh, Kw]")
            payload = quantize_ssfp_conv2d(value, bits=self.bits)
            return QuantizedPayload(payload.mantissa, payload.scale, payload.bits)
        if self.kind == "experts":
            if value.ndim != 3:
                raise ValueError("expert SSFP quantization expects [experts, Co, Ci]")
            items = [quantize_ssfp_linear(item, bits=self.bits) for item in value]
            return QuantizedPayload(
                np.ascontiguousarray(np.stack([item.mantissa for item in items])),
                np.ascontiguousarray(np.stack([item.scale for item in items])),
                self.bits,
            )
        raise NotImplementedError("SSFP ConvTranspose2d lowering is not available")


class SEFPQuantizer:
    """Quantize a matmul right-hand weight to SEFP8 mantissa/exponent."""

    def __init__(self, bits: Literal[8] = 8, kind: str = "matmul_rhs") -> None:
        if bits != 8:
            raise ValueError("SEFP weight quantization currently supports 8 bits")
        if kind not in ("matmul_rhs", "linear_rhs"):
            raise ValueError(f"unsupported SEFP weight kind {kind!r}")
        self.bits = bits
        self.kind = kind

    def quantize(self, value: NDArray[np.float16] | NDArray[np.float32]) -> SEFPPayload:
        if value.ndim != 2:
            raise ValueError("SEFP weight quantization expects a rank-two weight")
        if self.kind == "matmul_rhs":
            source = value
        elif self.kind == "linear_rhs":
            source = value.T
        else:
            raise NotImplementedError(f"SEFP kind {self.kind!r} has no lowering")
        import torch

        from .sefp import sefp_torch

        tensor = torch.from_numpy(np.array(source, dtype=np.float16, copy=True))
        mantissa, exponent = sefp_torch(
            tensor,
            dim=0,
            manbit=7,
            nshare=64,
            keep_bit_for_exp=True,
            return_padded=True,
            fix_sub_norm=True,
            round16=False,
        )
        exponent = exponent.to(torch.int8)
        if exponent.numel() and (int(exponent.min()) < -128 or int(exponent.max()) > 127):
            raise ValueError("SEFP exponent does not fit signed int8")
        return SEFPPayload(
            mantissa.numpy().astype(np.int8, copy=False),
            exponent.numpy(),
            self.bits,
        )
