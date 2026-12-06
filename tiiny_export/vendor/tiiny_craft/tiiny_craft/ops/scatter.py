"""Native scatter updates with static shape contracts and runtime INT32 indices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import scatter as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .indexing import _index_shape
from .tensor_core import shape_of


ScatterReduction = Literal["none", "add", "multiply"]


@operation(_mlir.scatter_nd)
def scatter_nd(
    data: Tensor,
    indices: Tensor,
    updates: Tensor,
    reduction: ScatterReduction = "none",
    *,
    saturate: bool = False,
) -> Tensor:
    """Update indexed slices; coordinates must lie in [-axis_size, axis_size).

    With reduction='none', index tuples must be unique. With 'add', repeated
    tuples accumulate including the original data. No runtime bounds checks.
    """
    ...


@dataclass(frozen=True)
class ScatterND:
    reduction: ScatterReduction = "none"
    saturate: bool = field(default=False, kw_only=True)

    @operation(_mlir.lower_scatter_nd)
    def __call__(self, data: Tensor, indices: Tensor, updates: Tensor) -> Tensor: ...


@operation(_mlir.scatter_elements)
def scatter_elements(
    data: Tensor, indices: Tensor, updates: Tensor, axis: int = 0, reduction: ScatterReduction = "none"
) -> Tensor:
    """Scatter per-element positions by constructing native ScatterND coordinates."""
    ...


@dataclass(frozen=True)
class ScatterElements:
    axis: int = 0
    reduction: ScatterReduction = "none"

    @operation(_mlir.lower_scatter_elements)
    def __call__(self, data: Tensor, indices: Tensor, updates: Tensor) -> Tensor: ...


def index_add(data: Tensor, index: Tensor, source: Tensor, dim: int = 0) -> Tensor:
    """Add source slices selected by a one-dimensional INT32 index vector.

    Returns a new SSA value; unlike xhquant's eager implementation, this does
    not mutate data. Runtime indices must be nonnegative and in bounds.
    """
    from .tensor import _axis
    from .tensor_core import reshape, transpose

    shape, positions, values = shape_of(data), _index_shape(index), shape_of(source)
    axis = _axis(dim, len(shape))
    if len(positions) != 1:
        raise ValueError("IndexAdd index must be a vector")
    expected = (*shape[:axis], positions[0], *shape[axis + 1 :])
    if values != expected:
        raise ValueError(f"IndexAdd source must have shape {expected}, got {values}")
    # torch's index_add decomposition uses index_put(accumulate=True).
    # ONNXScript lowers it by moving indexed slices first, then ScatterND add.
    order = (axis, *range(axis), *range(axis + 1, len(shape)))
    if axis != 0:
        data, source = transpose(data, order), transpose(source, order)
    result = scatter_nd(data, reshape(index, (positions[0], 1)), source, "add")
    if axis != 0:
        result = transpose(result, tuple(order.index(d) for d in range(len(shape))))
    return result


@dataclass(frozen=True)
class IndexAdd:
    dim: int = 0

    @operation(_mlir.lower_index_add)
    def __call__(self, data: Tensor, index: Tensor, source: Tensor) -> Tensor: ...
