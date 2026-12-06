"""Public static tensor assembly, indexing, selection and numeric casts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ..backends.mlir import tensor as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


DType = Literal["float16", "float32", "int8", "int16", "int32"]


def _axis(dim: int, rank: int) -> int:
    if type(dim) is not int or not -rank <= dim < rank:
        raise ValueError("axis must be an integer within tensor rank")
    return dim % rank


@operation(_mlir.concat)
def concat(values: Sequence[Tensor], dim: int = 0) -> Tensor: ...


@dataclass(frozen=True)
class Concat:
    dim: int = 0

    @operation(_mlir.lower_concat)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


@dataclass(frozen=True)
class Slice:
    """Static positive-step Python slicing along one axis; empty outputs are rejected."""

    dim: int
    start: int | None = None
    stop: int | None = None
    step: int = 1

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step <= 0:
            raise ValueError("Slice supports positive integer steps")
        if any(v is not None and type(v) is not int for v in (self.start, self.stop)):
            raise TypeError("Slice start/stop must be int or None")

    @operation(_mlir.lower_slice)
    def __call__(self, x: Tensor) -> Tensor: ...


def slice_tensor(x: Tensor, dim: int, start: int | None = None, stop: int | None = None, step: int = 1) -> Tensor:
    return Slice(dim, start, stop, step)(x)


@dataclass(frozen=True)
class Gather:
    """ONNX-style gather; runtime indices must be nonnegative and within the selected axis."""

    dim: int = 0

    @operation(_mlir.lower_gather)
    def __call__(self, x: Tensor, indices: Tensor) -> Tensor: ...


def gather(x: Tensor, indices: Tensor, dim: int = 0) -> Tensor:
    return Gather(dim)(x, indices)


@operation(_mlir.cast)
def cast(x: Tensor, dtype: DType, *, round_mode: Literal["rne", "rtz", "rnu"] | None = None) -> Tensor:
    """Convert dtype; float-to-integer truncates unless rounding is explicit."""
    ...


@dataclass(frozen=True)
class Cast:
    dtype: DType
    round_mode: Literal["rne", "rtz", "rnu"] | None = None

    @operation(_mlir.lower_cast)
    def __call__(self, x: Tensor) -> Tensor: ...


@operation(_mlir.where)
def where(condition: Tensor, x: Tensor, y: Tensor) -> Tensor: ...


class Where:
    @operation(_mlir.lower_where)
    def __call__(self, condition: Tensor, x: Tensor, y: Tensor) -> Tensor: ...
