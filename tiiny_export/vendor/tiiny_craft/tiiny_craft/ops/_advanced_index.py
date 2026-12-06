"""Typed indexing using native gathers and frontend coordinate broadcasting."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import _advanced_index as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .indexing import gather_nd
from .shape import expand
from .tensor import concat, gather
from .tensor_core import reshape, shape_of, transpose


@dataclass(frozen=True)
class _Index:
    value: Tensor
    scalar: bool


@operation(_mlir._normalize)
def _normalize(index: list[int] | list[bool] | Tensor, size: int) -> _Index: ...


def apply_indices(
    x: Tensor, axes: tuple[int, ...], indices: tuple[list[int] | list[bool] | Tensor, ...]
) -> Tensor:
    shape = shape_of(x)
    normalized = tuple(_normalize(index, shape[axis]) for axis, index in zip(axes, indices))
    remaining = tuple(axis for axis in range(len(shape)) if axis not in axes)
    if len(axes) == 1:
        axis, index = axes[0], normalized[0]
        if index.scalar and not remaining:
            raise ValueError("GetItem does not support rank-zero outputs")
        result = gather(x, index.value, axis)
        return reshape(result, tuple(shape[a] for a in remaining)) if index.scalar else result

    shapes = tuple(shape_of(index.value) for index in normalized)
    rank = max(map(len, shapes))
    padded = tuple((1,) * (rank - len(s)) + s for s in shapes)
    broadcast = tuple(max(dims) for dims in zip(*padded))
    if any(any(d not in (1, target) for d in dims) for dims, target in zip(zip(*padded), broadcast)):
        raise ValueError("GetItem index tensors have incompatible broadcast shapes")
    # ONNXScript's aten.index frontend broadcasts coordinate tensors then
    # uses GatherND. Keep negative coordinates and physical placement native.
    coordinates = concat(tuple(reshape(expand(index.value, broadcast), (*broadcast, 1)) for index in normalized), -1)
    ordered = transpose(x, (*axes, *remaining))
    result = gather_nd(ordered, coordinates)
    advanced_axes = tuple(axis for axis, index in zip(axes, normalized) if not index.scalar)
    if not advanced_axes:
        if not remaining:
            raise ValueError("GetItem does not support rank-zero outputs")
        return reshape(result, tuple(shape[a] for a in remaining))
    # Adjacent advanced axes replace their original position; separated axes
    # move the broadcast dimensions to the front. Scalar indices remove axes.
    if not any(advanced_axes[0] < axis < advanced_axes[-1] for axis in remaining):
        before = sum(axis < advanced_axes[0] for axis in remaining)
        if before:
            result = transpose(
                result, (*range(rank, rank + before), *range(rank), *range(rank + before, rank + len(remaining)))
            )
    return result
