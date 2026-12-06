"""SnakeBeta with explicit effective alpha/beta operands and backend-owned approximation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..backends.mlir import snake_beta as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight


def _validate(shape: tuple[int, ...], alpha: tuple[int, ...], beta: tuple[int, ...], eps: float) -> None:
    if type(eps) not in (int, float) or not isfinite(eps) or not 0 <= eps <= 65504:
        raise ValueError("SnakeBeta eps must be finite and in [0, 65504]")
    for name, dimensions in (("input", shape), ("alpha", alpha), ("beta", beta)):
        if not dimensions or any(d <= 0 for d in dimensions):
            raise ValueError(f"SnakeBeta {name} requires positive static tensor dimensions")
        padded = (1,) * (len(shape) - len(dimensions)) + dimensions
        if len(padded) != len(shape) or any(a not in (1, b) for a, b in zip(padded, shape)):
            raise ValueError(f"SnakeBeta {name} must broadcast to the input without expanding its shape")


@operation(_mlir.snake_beta)
def snake_beta(x: Tensor, alpha: Tensor | Weight, beta: Tensor | Weight, *, eps: float = 1e-9) -> Tensor:
    """Compute x + sin(alpha*x)^2 / (beta + eps), using effective, already exponentiated coefficients.

    Parameters follow ordinary trailing-axis broadcasting and must not expand x.
    The caller supplies coefficients for which beta + eps is nonzero.
    Torch evaluates the mathematical activation on the Session device/dtype.
    XH2 MLIR uses FP16 range reduction and a shared sin-squared LUT, without RVV Mod.
    Large FP16 phases lose fractional precision; this is not a bit-exact sine implementation.
    """
    ...


@dataclass(frozen=True)
class SnakeBeta:
    """Stateless operator; checkpoint bindings and coefficient ownership stay with the model."""

    eps: float = 1e-9

    def __call__(self, x: Tensor, alpha: Tensor | Weight, beta: Tensor | Weight) -> Tensor:
        return snake_beta(x, alpha, beta, eps=self.eps)
