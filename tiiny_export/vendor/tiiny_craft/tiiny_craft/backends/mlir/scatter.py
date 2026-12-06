"""MLIR implementations for scatter operator declarations."""

from __future__ import annotations

from typing import Literal

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.indexing import _index_shape


ScatterReduction = Literal["none", "add", "multiply"]


def scatter_nd(
    data: ir.Value,
    indices: ir.Value,
    updates: ir.Value,
    reduction: ScatterReduction = "none",
    *,
    saturate: bool = False,
) -> ir.Value:
    """Update indexed slices; coordinates must lie in [-axis_size, axis_size).

    With reduction='none', index tuples must be unique. With 'add', repeated
    tuples accumulate including the original data. No runtime bounds checks.
    """
    if type(saturate) is not bool:
        raise TypeError("saturate must be bool")
    if reduction == "multiply":
        raise NotImplementedError("ScatterND multiply reduction is not supported by native IR")
    if reduction not in ("none", "add"):
        raise ValueError("ScatterND reduction must be none, add or multiply")
    if saturate and (reduction != "add" or data.type.element_type != ir.F16Type.get()):
        raise ValueError("ScatterND saturate=True requires FP16 data and add reduction")
    shape, positions, values = shape_of(data), _index_shape(indices), shape_of(updates)
    depth = positions[-1]
    if depth > len(shape):
        raise ValueError("ScatterND index tuple length exceeds data rank")
    expected = (*positions[:-1], *shape[depth:])
    if values != expected:
        raise ValueError(f"ScatterND updates must have shape {expected}, got {values}")
    if updates.type.element_type != data.type.element_type:
        raise ValueError("ScatterND data and updates must have identical dtype")
    if any(size > np.iinfo(np.int32).max for size in shape[:depth]):
        raise ValueError("ScatterND indexed axis sizes must fit INT32")
    hmir.register_dialect(ir.Context.current)
    kind = hmir.ScatterNDReduction.None_ if reduction == "none" else hmir.ScatterNDReduction.Add
    return hmir.ScatterNdOp(data.type, data, indices, updates, reduction=kind, saturate=saturate).result


def scatter_elements(
    data: ir.Value,
    indices: ir.Value,
    updates: ir.Value,
    axis: int = 0,
    reduction: ScatterReduction = "none",
) -> ir.Value:
    """Scatter per-element positions by constructing native ScatterND coordinates."""
    import numpy as np

    from ...ir.tensor import reshape
    from ...ops.shape import expand
    from ...ops.tensor import _axis, concat

    shape, positions = shape_of(data), _index_shape(indices)
    rank = len(shape)
    axis = _axis(axis, rank)
    if len(positions) != rank or shape_of(updates) != positions:
        raise ValueError("ScatterElements indices must match data rank and updates shape")
    if any(size > shape[d] for d, size in enumerate(positions) if d != axis):
        raise ValueError("ScatterElements indices exceed data outside the selected axis")
    hmir.register_dialect(ir.Context.current)
    coordinates: list[ir.Value] = []
    for d in range(rank):
        if d == axis:
            coordinate = indices
        else:
            grid_shape = (1,) * d + (positions[d],) + (1,) * (rank - d - 1)
            grid_type = ir.RankedTensorType.get(grid_shape, ir.IntegerType.get_signed(32))
            grid = hmir.ConstantOp(
                grid_type,
                ir.DenseElementsAttr.get(np.arange(positions[d], dtype=np.int32).reshape(grid_shape), type=grid_type),
            ).result
            coordinate = expand(grid, positions)
        coordinates.append(reshape(coordinate, (*positions, 1)))
    return scatter_nd(data, concat(coordinates, -1), updates, reduction)


def lower_scatter_nd(self, data: ir.Value, indices: ir.Value, updates: ir.Value) -> ir.Value:
    from ...ops.scatter import scatter_nd

    return scatter_nd(data, indices, updates, self.reduction, saturate=self.saturate)


def lower_scatter_elements(self, data: ir.Value, indices: ir.Value, updates: ir.Value) -> ir.Value:
    from ...ops.scatter import scatter_elements

    return scatter_elements(data, indices, updates, self.axis, self.reduction)


def lower_index_add(self, data: ir.Value, index: ir.Value, source: ir.Value) -> ir.Value:
    from ...ops.scatter import index_add

    return index_add(data, index, source, self.dim)
