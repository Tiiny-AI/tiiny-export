"""Native reductions with explicit axes, dtype and output shape contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..backends.mlir import reduction as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import DType


ReduceKind = Literal["sum", "mean", "max", "min", "prod", "squaremean", "argmax", "argmin"]
Axes = int | tuple[int, ...] | None


@dataclass(frozen=True)
class Reduce:
    kind: ReduceKind
    dim: Axes = None
    keepdim: bool = False
    dtype: DType = "float16"
    saturate: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("sum", "mean", "max", "min", "prod", "squaremean", "argmax", "argmin"):
            raise ValueError("unsupported reduction kind")
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if type(self.keepdim) is not bool:
            raise TypeError("keepdim must be bool")
        if self.dtype not in ("float16", "float32", "int8", "int16", "int32"):
            raise ValueError("unsupported reduction output dtype")
        if self.dtype != "float16" and self.kind != "sum":
            raise ValueError("only sum supports an explicit float32 or integer output dtype")
        if self.dim is not None:
            dims = (self.dim,) if type(self.dim) is int else tuple(self.dim)
            if not dims or any(type(d) is not int for d in dims):
                raise ValueError("dim must contain integer axes and must not be empty")
            object.__setattr__(self, "dim", dims)
        if self.kind in ("argmax", "argmin") and (self.dim is None or len(self.dim) != 1):
            raise ValueError("arg reductions require exactly one explicit axis")

    @operation(_mlir.lower_reduce)
    def __call__(self, x: Tensor) -> Tensor: ...


def reduce_sum(
    x: Tensor, dim: Axes = None, *, keepdim: bool = False, dtype: DType = "float16", saturate: bool = True
) -> Tensor:
    return Reduce("sum", dim, keepdim, dtype, saturate)(x)


def reduce_mean(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    return Reduce("mean", dim, keepdim, saturate=saturate)(x)


def reduce_max(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    return Reduce("max", dim, keepdim, saturate=saturate)(x)


def reduce_min(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    return Reduce("min", dim, keepdim, saturate=saturate)(x)


def reduce_prod(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    return Reduce("prod", dim, keepdim, saturate=saturate)(x)


def reduce_square_mean(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    return Reduce("squaremean", dim, keepdim, saturate=saturate)(x)


def argmax(x: Tensor, dim: int, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    """Native first-index ArgMax with fixed INT32 output; nonfinite behavior follows the backend."""
    return Reduce("argmax", dim, keepdim, saturate=saturate)(x)


def argmin(x: Tensor, dim: int, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    """Native first-index ArgMin with fixed INT32 output; nonfinite behavior follows the backend."""
    return Reduce("argmin", dim, keepdim, saturate=saturate)(x)


def reduce_l1(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor:
    from .activation import abs

    return reduce_sum(abs(x), dim, keepdim=keepdim, saturate=saturate)


@operation(_mlir.reduce_l2)
def reduce_l2(x: Tensor, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> Tensor: ...
