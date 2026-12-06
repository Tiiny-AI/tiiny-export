"""Elementwise aggregation across an explicit tensor sequence, not reduction axes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..backends.mlir import aggregate as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .binary import add, maximum, minimum, mul


@operation(_mlir._aggregate)
def _aggregate(values: Sequence[Tensor], operation: Callable[[Tensor, Tensor], Tensor]) -> Tensor: ...


@operation(_mlir._sum_add)
def _sum_add(lhs: Tensor, rhs: Tensor) -> Tensor: ...


def sum_tensors(values: Sequence[Tensor]) -> Tensor:
    return _aggregate(values, _sum_add)


@operation(_mlir.mean_tensors)
def mean_tensors(values: Sequence[Tensor]) -> Tensor: ...


def max_tensors(values: Sequence[Tensor]) -> Tensor:
    """Left-fold native Binary Max; an explicit composition, not a variadic converter."""
    return _aggregate(values, maximum)


def min_tensors(values: Sequence[Tensor]) -> Tensor:
    """Left-fold native Binary Min; an explicit composition, not a variadic converter."""
    return _aggregate(values, minimum)


class Sum:
    @operation(_mlir.lower_sum)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


class Mean:
    @operation(_mlir.lower_mean)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


class Max:
    @operation(_mlir.lower_max)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


class Min:
    @operation(_mlir.lower_min)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


def addcmul(x: Tensor, tensor1: Tensor, tensor2: Tensor, value: int | float = 1) -> Tensor:
    """x + value * tensor1 * tensor2; separate native operations, no fused rounding guarantee."""
    if type(value) not in (int, float):
        raise TypeError("addcmul value must be int or float")
    # ONNXScript aten_addcmul multiplies value into tensor1 first.
    return add(x, mul(mul(tensor1, value), tensor2))


@dataclass(frozen=True)
class Addcmul:
    value: int | float = 1

    @operation(_mlir.lower_addcmul)
    def __call__(self, x: Tensor, tensor1: Tensor, tensor2: Tensor) -> Tensor: ...
