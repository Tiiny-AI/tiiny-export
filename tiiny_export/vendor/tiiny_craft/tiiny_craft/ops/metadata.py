"""Compile-time metadata and shape-only constant construction for static graphs."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import metadata as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import DType as TensorDType
from .tensor import _axis, cast
from .tensor_core import shape_of


def shape(x: Tensor) -> tuple[int, ...]:
    return shape_of(x)


def size(x: Tensor, dim: int | None = None) -> tuple[int, ...] | int:
    dimensions = shape_of(x)
    return dimensions if dim is None else dimensions[_axis(dim, len(dimensions))]


@operation(_mlir.dtype)
def dtype(x: Tensor) -> TensorDType: ...


def type_as(x: Tensor, other: Tensor) -> Tensor:
    return cast(x, dtype(other))


def _like(x: Tensor, value: int, target_dtype: TensorDType | None) -> Tensor:
    from .creation import full

    return full(shape_of(x), value, dtype(x) if target_dtype is None else target_dtype)


def ones_like(x: Tensor, *, dtype: TensorDType | None = None) -> Tensor:
    return _like(x, 1, dtype)


def zeros_like(x: Tensor, *, dtype: TensorDType | None = None) -> Tensor:
    return _like(x, 0, dtype)


class Shape:
    @operation(_mlir.lower_shape)
    def __call__(self, x: Tensor) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class Size:
    dim: int | None = None

    @operation(_mlir.lower_size)
    def __call__(self, x: Tensor) -> tuple[int, ...] | int: ...


class DType:
    @operation(_mlir.lower_d_type)
    def __call__(self, x: Tensor) -> TensorDType: ...


class Type_as:
    @operation(_mlir.lower_type_as)
    def __call__(self, x: Tensor, other: Tensor) -> Tensor: ...


class OnesLike:
    @operation(_mlir.lower_ones_like)
    def __call__(self, x: Tensor, *, dtype: TensorDType | None = None) -> Tensor: ...


class ZerosLike:
    @operation(_mlir.lower_zeros_like)
    def __call__(self, x: Tensor, *, dtype: TensorDType | None = None) -> Tensor: ...
