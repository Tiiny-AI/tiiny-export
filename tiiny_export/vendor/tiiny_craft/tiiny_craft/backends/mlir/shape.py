"""MLIR implementations for shape operator declarations."""

from __future__ import annotations

from collections.abc import Sequence

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of
from ...ops.tensor import _axis, concat


def expand(x: ir.Value, shape: Sequence[int]) -> ir.Value:
    source, target = shape_of(x), tuple(shape)
    if len(target) < len(source) or any(type(d) is not int or d <= 0 for d in target):
        raise ValueError("expand requires positive target dimensions and rank >= input rank")
    padded = (1,) * (len(target) - len(source)) + source
    if any(a != b and a != 1 for a, b in zip(padded, target)):
        raise ValueError("expand can only enlarge singleton dimensions")
    if source != padded:
        x = reshape(x, padded)
    if padded == target:
        return x
    hmir.register_dialect(ir.Context.current)
    return hmir.TileOp(
        ir.RankedTensorType.get(target, x.type.element_type), x, tuple(b // a for a, b in zip(padded, target))
    ).result


def stack(values: Sequence[ir.Value], dim: int = 0) -> ir.Value:
    values = tuple(values)
    if not values:
        raise ValueError("stack requires at least one tensor")
    shape = shape_of(values[0])
    if any(shape_of(v) != shape or v.type.element_type != values[0].type.element_type for v in values):
        raise ValueError("stack requires identical shapes and dtypes")
    axis = _axis(dim, len(shape) + 1)
    expanded = (*shape[:axis], 1, *shape[axis:])
    return concat(tuple(reshape(v, expanded) for v in values), axis)


def split(x: ir.Value, sections: int | tuple[int, ...], dim: int = 0) -> tuple[ir.Value, ...]:
    shape = shape_of(x)
    axis = _axis(dim, len(shape))
    if type(sections) is int:
        if sections <= 0:
            raise ValueError("split size must be positive")
        sizes = tuple(min(sections, shape[axis] - i) for i in range(0, shape[axis], sections))
    else:
        sizes = tuple(sections)
        if not sizes or any(type(v) is not int or v <= 0 for v in sizes) or sum(sizes) != shape[axis]:
            raise ValueError("split sections must be positive and cover the selected axis")
    types = []
    for size in sizes:
        output = list(shape)
        output[axis] = size
        types.append(ir.RankedTensorType.get(output, x.type.element_type))
    hmir.register_dialect(ir.Context.current)
    return tuple(hmir.SplitOp(types, x, axis, sections=sizes).results)


def repeat(x: ir.Value, repeats: Sequence[int]) -> ir.Value:
    """PyTorch repeat semantics; additional leading repetition axes are allowed."""
    shape, repeats = shape_of(x), tuple(repeats)
    if len(repeats) < len(shape) or any(type(r) is not int or r <= 0 for r in repeats):
        raise ValueError("repeat requires positive integer repeats and at least input rank entries")
    padded = (1,) * (len(repeats) - len(shape)) + shape
    if padded != shape:
        x = reshape(x, padded)
    hmir.register_dialect(ir.Context.current)
    output = tuple(size * count for size, count in zip(padded, repeats, strict=True))
    return hmir.TileOp(ir.RankedTensorType.get(output, x.type.element_type), x, repeats).result


def lower_expand(self, x: ir.Value) -> ir.Value:
    from ...ops.shape import expand

    return expand(x, self.shape)


def lower_stack(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.shape import stack

    return stack(values, self.dim)


def lower_split(self, x: ir.Value) -> tuple[ir.Value, ...]:
    from ...ops.shape import split

    return split(x, self.sections, self.dim)


def lower_repeat(self, x: ir.Value) -> ir.Value:
    from ...ops.shape import repeat

    return repeat(x, self.repeats)


def lower_tile(self, x: ir.Value) -> ir.Value:
    from ...ops.shape import tile

    return tile(x, self.repeats)


def lower_repeat_interleave(self, x: ir.Value) -> ir.Value:
    from ...ops.shape import repeat_interleave

    return repeat_interleave(x, self.repeats, self.dim)


def lower_chunk(self, x: ir.Value) -> tuple[ir.Value, ...]:
    from ...ops.shape import chunk

    return chunk(x, self.chunks, self.dim)


def lower_unbind(self, x: ir.Value) -> tuple[ir.Value, ...]:
    from ...ops.shape import unbind

    return unbind(x, self.dim)
