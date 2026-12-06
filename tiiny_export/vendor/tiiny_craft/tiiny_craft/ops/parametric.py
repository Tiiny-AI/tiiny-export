"""Parameterized activations with explicit tensor slopes and static scalar attributes."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..backends.mlir import parametric as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight
from .activation import _unary
from .lut import LUT, LUTTable
from .tensor_core import f16_shape


def celu(x: Tensor, alpha: float = 1.0) -> Tensor:
    if type(alpha) not in (int, float) or not isfinite(alpha) or not 2**-149 <= abs(alpha) <= 3.4028234663852886e38:
        raise ValueError("CELU alpha must be finite and nonzero in the FP32 range")
    return _unary(x, "celu", alpha=alpha)


@dataclass(frozen=True)
class Celu:
    alpha: float = 1.0

    @operation(_mlir.lower_celu)
    def __call__(self, x: Tensor) -> Tensor: ...


def thresholded_relu(x: Tensor, alpha: float = 1.0) -> Tensor:
    return _unary(x, "thresholdedrelu", alpha=alpha)


@dataclass(frozen=True)
class ThresholdedRelu:
    alpha: float = 1.0

    @operation(_mlir.lower_thresholded_relu)
    def __call__(self, x: Tensor) -> Tensor: ...


def shrink(x: Tensor, bias: float = 0.0, lambd: float = 0.5) -> Tensor:
    """Native Shrink parameters, independent of the ONNX parser's bias/lambd gap."""
    f16_shape(x)
    if type(lambd) not in (int, float) or not isfinite(lambd) or lambd < 0:
        raise ValueError("Shrink lambd must be finite and nonnegative")
    if type(bias) not in (int, float) or not isfinite(bias):
        raise ValueError("Shrink bias must be finite")
    return _unary(x, "shrink", alpha=lambd, gamma=bias)


@dataclass(frozen=True)
class Shrink:
    bias: float = 0.0
    lambd: float = 0.5

    @operation(_mlir.lower_shrink)
    def __call__(self, x: Tensor) -> Tensor: ...


@operation(_mlir.prelu)
def prelu(x: Tensor, slope: Tensor | Weight) -> Tensor:
    """ONNX-style broadcast slope; no implicit channel-axis interpretation."""
    ...


class PReLU:
    @operation(_mlir.lower_p_re_lu)
    def __call__(self, x: Tensor, slope: Tensor | Weight) -> Tensor: ...


def inverse_sigmoid(x: Tensor, table: LUTTable | Tensor) -> Tensor:
    """Use the frontend's supplied LUT; epsilon belongs to table generation."""
    return LUT()(x, table)


class InverseSigmoid:
    @operation(_mlir.lower_inverse_sigmoid)
    def __call__(self, x: Tensor, table: LUTTable | Tensor) -> Tensor: ...
