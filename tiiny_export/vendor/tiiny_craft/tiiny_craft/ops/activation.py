"""Native nonlinear operations with explicit integer edge semantics."""

from __future__ import annotations

from ..backends.mlir import activation as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor_core import silu


@operation(_mlir._unary)
def _unary(
    x: Tensor, kind: str, *, alpha: float | None = None, gamma: float | None = None, approximate: bool | None = None
) -> Tensor: ...


@operation(_mlir.lut_activation)
def lut_activation(x: Tensor, table: Tensor, *, kind: str) -> Tensor:
    """Declare SiLU/sigmoid/softplus/exp with an explicit cached-v2 compiler table.

    The caller supplies the 280-element FP16 table for the declared function.
    MLIR retains that table; Torch evaluates the mathematical function without
    reading or emulating its quantized lookup representation.
    """
    ...


@operation(_mlir.softmax_exp)
def softmax_exp(x: Tensor) -> Tensor:
    """Exponentiate max-subtracted scores using the native softmax LUT."""
    ...


def gelu(x: Tensor, *, approximate: bool = False) -> Tensor:
    if type(approximate) is not bool:
        raise TypeError("approximate must be bool (False: erf, True: tanh)")
    return _unary(x, "gelu", approximate=approximate)


def leaky_relu(x: Tensor, *, negative_slope: float = 0.01) -> Tensor:
    return _unary(x, "leakyrelu", alpha=negative_slope)


def elu(x: Tensor, *, alpha: float = 1.0) -> Tensor:
    return _unary(x, "elu", alpha=alpha)


def relu(x: Tensor) -> Tensor:
    return _unary(x, "relu")


def sigmoid(x: Tensor) -> Tensor:
    return _unary(x, "sigmoid")


def tanh(x: Tensor) -> Tensor:
    return _unary(x, "tanh")


def exp(x: Tensor) -> Tensor:
    return _unary(x, "exp")


def log(x: Tensor) -> Tensor:
    return _unary(x, "log")


def sqrt(x: Tensor) -> Tensor:
    return _unary(x, "sqrt")


def rsqrt(x: Tensor) -> Tensor:
    return _unary(x, "rsqrt")


def abs(x: Tensor) -> Tensor:
    return _unary(x, "abs")


def neg(x: Tensor) -> Tensor:
    return _unary(x, "neg")


def hardswish(x: Tensor) -> Tensor:
    return _unary(x, "hardswish")


def hardsigmoid(x: Tensor) -> Tensor:
    """Use HMCC HardSigmoid semantics, including its native slope and rounding."""
    return _unary(x, "hardsigmoid")


__all__ = [
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cosh",
    "sinh",
    "tan",
    "erf",
    "ceil",
    "floor",
    "round",
    "sign",
    "reciprocal",
    "selu",
    "softplus",
    "softsign",
    "mish",
    "clip",
    "pow",
    "sin",
    "cos",
    "relu",
    "sigmoid",
    "tanh",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "abs",
    "neg",
    "hardswish",
    "hardsigmoid",
    "gelu",
    "leaky_relu",
    "elu",
    "silu",
    "lut_activation",
]


def sin(x: Tensor) -> Tensor:
    return _unary(x, "sin")


def cos(x: Tensor) -> Tensor:
    return _unary(x, "cos")


@operation(_mlir.clip)
def clip(
    x: Tensor, minimum: Tensor | int | float | None = None, maximum: Tensor | int | float | None = None
) -> Tensor:
    """Clamp with broadcast bounds of the same dtype; crossed bounds select maximum.

    Python scalars use the input dtype without promotion. Integer tensors require
    integer bounds. Outward scalar dtype limits are elided by the frontend.
    Tensor bounds may expand the output shape.
    This broadcast extension uses native Max/Min, including their NaN behavior;
    it does not emulate PyTorch bound propagation.
    """
    ...


@operation(_mlir.pow)
def pow(x: Tensor, exponent: int | float) -> Tensor:
    """Frontend-supported identity/square; other exponents require an explicit LUT.

    The XH2 non-LUT converter repeats squaring for general exponents. Until
    that frontend contract is corrected, do not substitute a craft algorithm.
    """
    ...


def ceil(x: Tensor) -> Tensor:
    return _unary(x, "ceil")


def floor(x: Tensor) -> Tensor:
    return _unary(x, "floor")


def round(x: Tensor) -> Tensor:
    """Use native Unary Round; no PyTorch ties-to-even conversion is inserted."""
    return _unary(x, "round")


def sign(x: Tensor) -> Tensor:
    return _unary(x, "sign")


def reciprocal(x: Tensor) -> Tensor:
    return _unary(x, "reciprocal")


def selu(x: Tensor, *, alpha: float = 1.67326, gamma: float = 1.0507) -> Tensor:
    """Native SELU with HMCC frontend defaults; explicit coefficients remain configurable."""
    return _unary(x, "selu", alpha=alpha, gamma=gamma)


def softplus(x: Tensor) -> Tensor:
    return _unary(x, "softplus")


def softsign(x: Tensor) -> Tensor:
    return _unary(x, "softsign")


def mish(x: Tensor) -> Tensor:
    return _unary(x, "mish")


def acos(x: Tensor) -> Tensor:
    return _unary(x, "acos")


def acosh(x: Tensor) -> Tensor:
    return _unary(x, "acosh")


def asin(x: Tensor) -> Tensor:
    return _unary(x, "asin")


def asinh(x: Tensor) -> Tensor:
    return _unary(x, "asinh")


def atan(x: Tensor) -> Tensor:
    return _unary(x, "atan")


def atanh(x: Tensor) -> Tensor:
    return _unary(x, "atanh")


def cosh(x: Tensor) -> Tensor:
    return _unary(x, "cosh")


def sinh(x: Tensor) -> Tensor:
    return _unary(x, "sinh")


def tan(x: Tensor) -> Tensor:
    return _unary(x, "tan")


def erf(x: Tensor) -> Tensor:
    return _unary(x, "erf")
