"""MLIR implementations for getitem operator declarations."""

from __future__ import annotations

from types import EllipsisType
from typing import TypeAlias

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of
from ...ops._advanced_index import apply_indices


IndexPart: TypeAlias = int | slice | EllipsisType | None | list[int] | list[bool] | ir.Value
TensorIndex: TypeAlias = IndexPart | tuple[IndexPart, ...]


def getitem(x: ir.Value, index: TensorIndex) -> ir.Value:
    """Basic indexing with static integers, positive slices, ellipsis and new axes.

    INT32 tensors, integer lists or static boolean lists can mix with basic indexing. Runtime
    indices must lie in [-size,size); duplicates and negative indices are valid.
    Index tensors broadcast together. Static boolean lists select one axis and
    must match its length. Runtime boolean masks and empty/scalar outputs are
    unsupported.
    """
    if isinstance(index, (list, ir.Value)):
        return apply_indices(x, (0,), (index,))
    shape = shape_of(x)
    parts = index if isinstance(index, tuple) else (index,)
    if any(
        part is not None
        and part is not Ellipsis
        and type(part) not in (int, slice, list)
        and not isinstance(part, ir.Value)
        for part in parts
    ):
        raise TypeError("GetItem requires int/slice/Ellipsis/None, integer/boolean lists or INT32 tensors")
    if sum(part is Ellipsis for part in parts) > 1:
        raise IndexError("GetItem allows at most one ellipsis")
    consumed = sum(part is not None and part is not Ellipsis for part in parts)
    if consumed > len(shape):
        raise IndexError("too many indices for tensor")
    missing = len(shape) - consumed
    if any(part is Ellipsis for part in parts):
        position = next(i for i, part in enumerate(parts) if part is Ellipsis)
        parts = (*parts[:position], *(slice(None),) * missing, *parts[position + 1 :])
    else:
        parts = (*parts, *(slice(None),) * missing)
    if any(isinstance(part, (list, ir.Value)) for part in parts):
        basic = tuple(slice(None) if isinstance(part, (list, ir.Value)) else part for part in parts)
        selected = getitem(x, basic)
        axes: list[int] = []
        indices: list[list[int] | list[bool] | ir.Value] = []
        axis = 0
        for part in parts:
            if isinstance(part, (list, ir.Value)):
                axes.append(axis)
                indices.append(part)
            if type(part) is not int:
                axis += 1
        return apply_indices(selected, tuple(axes), tuple(indices))
    starts: list[int] = []
    ends: list[int] = []
    steps: list[int] = []
    sliced: list[int] = []
    target: list[int] = []
    axis = 0
    for part in parts:
        if part is None:
            target.append(1)
            continue
        size = shape[axis]
        axis += 1
        if type(part) is int:
            if not -size <= part < size:
                raise IndexError("GetItem integer index out of range")
            start, stop, step = part % size, part % size + 1, 1
            count = 1
        else:
            if any(value is not None and type(value) is not int for value in (part.start, part.stop, part.step)):
                raise TypeError("GetItem slice bounds must be static integers")
            if part.step is not None and part.step <= 0:
                raise ValueError("GetItem requires a positive slice step")
            start, stop, step = part.indices(size)
            count = len(range(start, stop, step))
            if count == 0:
                raise ValueError("GetItem does not support empty outputs")
            target.append(count)
        starts.append(start)
        ends.append(stop)
        steps.append(step)
        sliced.append(count)
    if not target:
        raise ValueError("GetItem does not support rank-zero outputs")
    hmir.register_dialect(ir.Context.current)
    result = hmir.SliceOp(ir.RankedTensorType.get(sliced, x.type.element_type), x, starts, ends, steps).result
    return reshape(result, target) if target != sliced else result


def lower_get_item(self, x: ir.Value, index: TensorIndex) -> ir.Value:
    from ...ops.getitem import getitem

    return getitem(x, index)
