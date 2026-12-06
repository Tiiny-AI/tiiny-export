"""Native static softmax with the compiler's exponential LUT format."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import softmax as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._native_softmax)
def _native_softmax(
    x: Tensor, dim: int, *, history: Tensor | None = None, sink: Tensor | None = None, saturate: bool = False, exp_scale: float = 1.0
) -> Tensor: ...


@dataclass(frozen=True)
class Softmax:
    dim: int = -1
    saturate: bool = field(default=False, kw_only=True)
    exp_scale: float = field(default=1.0, kw_only=True)

    @operation(_mlir.lower_softmax)
    def __call__(self, x: Tensor) -> Tensor: ...


def softmax(x: Tensor, dim: int = -1, *, saturate: bool = False, exp_scale: float = 1.0) -> Tensor:
    return Softmax(dim, saturate=saturate, exp_scale=exp_scale)(x)


def log_softmax(x: Tensor, dim: int = -1, *, saturate: bool = False) -> Tensor:
    """Match HMCC's LogSoftmax frontend: native Softmax followed by Unary(Log)."""
    from .activation import log

    return log(softmax(x, dim, saturate=saturate))


@dataclass(frozen=True)
class LogSoftmax:
    dim: int = -1
    saturate: bool = field(default=False, kw_only=True)

    @operation(_mlir.lower_log_softmax)
    def __call__(self, x: Tensor) -> Tensor: ...
