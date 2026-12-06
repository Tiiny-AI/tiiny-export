"""Static expansion, stacking and splitting without implicit alignment padding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..backends.mlir import shape as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import _axis
from .tensor_core import reshape, shape_of


@operation(_mlir.expand)
def expand(x: Tensor, shape: Sequence[int]) -> Tensor: ...


@dataclass(frozen=True)
class Expand:
    shape: tuple[int, ...]

    @operation(_mlir.lower_expand)
    def __call__(self, x: Tensor) -> Tensor: ...


@operation(_mlir.stack)
def stack(values: Sequence[Tensor], dim: int = 0) -> Tensor: ...


@dataclass(frozen=True)
class Stack:
    dim: int = 0

    @operation(_mlir.lower_stack)
    def __call__(self, values: Sequence[Tensor]) -> Tensor: ...


@operation(_mlir.split)
def split(x: Tensor, sections: int | tuple[int, ...], dim: int = 0) -> tuple[Tensor, ...]: ...


@dataclass(frozen=True)
class Split:
    sections: int | tuple[int, ...]
    dim: int = 0

    @operation(_mlir.lower_split)
    def __call__(self, x: Tensor) -> tuple[Tensor, ...]: ...


@operation(_mlir.repeat)
def repeat(x: Tensor, repeats: Sequence[int]) -> Tensor:
    """PyTorch repeat semantics; additional leading repetition axes are allowed."""
    ...


@dataclass(frozen=True)
class Repeat:
    repeats: tuple[int, ...]

    @operation(_mlir.lower_repeat)
    def __call__(self, x: Tensor) -> Tensor: ...


def tile(x: Tensor, repeats: Sequence[int]) -> Tensor:
    """ONNX Tile semantics: one static positive repeat count for each input axis."""
    repeats = tuple(repeats)
    if len(repeats) != len(shape_of(x)):
        raise ValueError("tile repeats must have exactly input rank entries")
    return repeat(x, repeats)


@dataclass(frozen=True)
class Tile:
    repeats: tuple[int, ...]

    @operation(_mlir.lower_tile)
    def __call__(self, x: Tensor) -> Tensor: ...


def repeat_interleave(x: Tensor, repeats: int, dim: int | None = None) -> Tensor:
    """Repeat each element a static number of times; dim=None first flattens input."""
    from math import prod

    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeat_interleave requires a positive integer repeats")
    shape = shape_of(x)
    if dim is None:
        shape = (prod(shape),)
        x = reshape(x, shape)
        axis = 0
    else:
        axis = _axis(dim, len(shape))
    expanded = (*shape[: axis + 1], 1, *shape[axis + 1 :])
    counts = (1,) * (axis + 1) + (repeats,) + (1,) * (len(shape) - axis - 1)
    result = repeat(reshape(x, expanded), counts)
    return reshape(result, (*shape[:axis], shape[axis] * repeats, *shape[axis + 1 :]))


@dataclass(frozen=True)
class RepeatInterleave:
    repeats: int
    dim: int | None = None

    @operation(_mlir.lower_repeat_interleave)
    def __call__(self, x: Tensor) -> Tensor: ...


def chunk(x: Tensor, chunks: int, dim: int = 0) -> tuple[Tensor, ...]:
    """PyTorch chunk semantics: may return fewer outputs than requested."""
    if type(chunks) is not int or chunks <= 0:
        raise ValueError("chunks must be a positive integer")
    shape = shape_of(x)
    axis = _axis(dim, len(shape))
    size = (shape[axis] + chunks - 1) // chunks
    return split(x, size, axis)


@dataclass(frozen=True)
class Chunk:
    chunks: int
    dim: int = 0

    @operation(_mlir.lower_chunk)
    def __call__(self, x: Tensor) -> tuple[Tensor, ...]: ...


def unbind(x: Tensor, dim: int = 0) -> tuple[Tensor, ...]:
    shape = shape_of(x)
    axis = _axis(dim, len(shape))
    if len(shape) == 1:
        raise ValueError("unbind of rank-1 input produces unsupported rank-zero tensors")
    target = (*shape[:axis], *shape[axis + 1 :])
    return tuple(reshape(part, target) for part in split(x, 1, axis))


@dataclass(frozen=True)
class Unbind:
    dim: int = 0

    @operation(_mlir.lower_unbind)
    def __call__(self, x: Tensor) -> tuple[Tensor, ...]: ...
