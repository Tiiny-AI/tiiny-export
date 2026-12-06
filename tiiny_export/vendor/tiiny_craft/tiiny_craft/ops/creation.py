"""Compact static splat constants, independent of checkpoint weight binding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..backends.mlir import creation as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import DType


@operation(_mlir.full)
def full(shape: Sequence[int], value: int | float, dtype: DType = "float32") -> Tensor:
    """Create a dense splat without materializing a shape-sized host array."""
    ...


@operation(_mlir.arange)
def arange(
    start: int | float, end: int | float | None = None, step: int | float = 1, *, dtype: DType | None = None
) -> Tensor:
    """Static half-open sequence; integer inference uses INT32 rather than INT64."""
    ...


@dataclass(frozen=True)
class Arange:
    dtype: DType | None = None

    @operation(_mlir.lower_arange)
    def __call__(self, start: int | float, end: int | float | None = None, step: int | float = 1) -> Tensor: ...
