"""MLIR implementations for tensor operator declarations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of


DType = Literal["float16", "float32", "int8", "int16", "int32"]


def concat(values: Sequence[ir.Value], dim: int = 0) -> ir.Value:
    from ...ops.tensor import _axis

    values = tuple(values)
    if not values:
        raise ValueError("concat requires at least one tensor")
    shapes = tuple(shape_of(v) for v in values)
    axis = _axis(dim, len(shapes[0]))
    element = values[0].type.element_type
    for value, shape in zip(values, shapes, strict=True):
        if (
            value.type.element_type != element
            or len(shape) != len(shapes[0])
            or any(a != b for i, (a, b) in enumerate(zip(shape, shapes[0])) if i != axis)
        ):
            raise ValueError("concat requires identical dtype and matching non-concat dimensions")
    output = list(shapes[0])
    output[axis] = sum(shape[axis] for shape in shapes)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConcatOp(ir.RankedTensorType.get(output, element), values, axis).result


def lower_slice(self, x: ir.Value) -> ir.Value:
    from ...ops.tensor import _axis

    packed = isinstance(x.type, ir.RankedTensorType) and x.type.encoding is not None
    if packed:
        if (x.type.rank != 4 or str(x.type.encoding) != '#hmcc<ti pack=g32e8>'
                or x.type.element_type != ir.IntegerType.get_signed(8)
                or _axis(self.dim, 4) != 1 or self.step != 1):
            raise ValueError('packed Slice supports only contiguous G32E8 HMFP8 head-axis windows')
        # Both K(D-axis) and V(token-axis) exponent groups remain whole.
        shape = tuple(x.type.shape)
    else:
        shape = shape_of(x)
    axis = _axis(self.dim, len(shape))
    start, stop, step = slice(self.start, self.stop, self.step).indices(shape[axis])
    output = list(shape)
    output[axis] = len(range(start, stop, step))
    if output[axis] == 0:
        raise ValueError("Slice does not support empty output")
    starts, ends, steps = [0] * len(shape), list(shape), [1] * len(shape)
    starts[axis], ends[axis], steps[axis] = start, stop, step
    hmir.register_dialect(ir.Context.current)
    output_type = ir.RankedTensorType.get(output, x.type.element_type, x.type.encoding)
    return hmir.SliceOp(output_type, x, starts, ends, steps).result


def lower_gather(self, x: ir.Value, indices: ir.Value) -> ir.Value:
    from ...ops.tensor import _axis

    shape = shape_of(x)

    if isinstance(indices.type, ir.RankedTensorType) and indices.type.rank == 0:
        if indices.type.encoding is not None:
            raise ValueError("Gather requires unpacked logical indices")
        index_shape = ()
    else:
        index_shape = shape_of(indices)
    axis = _axis(self.dim, len(shape))
    if indices.type.element_type != ir.IntegerType.get_signed(32):
        raise ValueError("Gather requires int32 indices")
    output = (*shape[:axis], *index_shape, *shape[axis + 1 :])
    hmir.register_dialect(ir.Context.current)
    if not index_shape:
        # Keep the kernel's indices ranked: native layout assignment cannot
        # handle rank-0 reshapes left by scalar-index producers.
        indices = hmir.ReshapeOp(ir.RankedTensorType.get((1,), indices.type.element_type), indices, [1]).result
        gathered = (*shape[:axis], 1, *shape[axis + 1 :])
        result = hmir.GatherOp(ir.RankedTensorType.get(gathered, x.type.element_type), x, indices, axis).result
        return hmir.ReshapeOp(ir.RankedTensorType.get(output, x.type.element_type), result, output).result
    return hmir.GatherOp(ir.RankedTensorType.get(output, x.type.element_type), x, indices, axis).result


def cast(x: ir.Value, dtype: DType, *, round_mode: Literal["rne", "rtz", "rnu"] | None = None) -> ir.Value:
    """Convert dtype; float-to-integer truncates unless rounding is explicit."""
    if round_mode not in (None, "rne", "rtz", "rnu"):
        raise ValueError("cast round_mode must be rne, rtz, rnu or None")
    shape = shape_of(x)
    if dtype == "float16":
        element = ir.F16Type.get()
    elif dtype == "float32":
        element = ir.F32Type.get()
    elif dtype in ("int8", "int16", "int32"):
        element = ir.IntegerType.get_signed(int(dtype[3:]))
    else:
        raise ValueError("unsupported cast dtype")
    if round_mode == "rnu" and (x.type.element_type != ir.F32Type.get() or element != ir.F16Type.get()):
        raise ValueError("cast round_mode rnu only supports FP32 to FP16")
    if element == x.type.element_type:
        return x
    hmir.register_dialect(ir.Context.current)
    if round_mode is None:
        round_mode = (
            "rtz"
            if isinstance(x.type.element_type, (ir.F16Type, ir.F32Type)) and isinstance(element, ir.IntegerType)
            else "rne"
        )
    return hmir.CastOp(
        ir.RankedTensorType.get(shape, element),
        x,
        cast_round_mode=ir.Attribute.parse(f"#hmir<cast_round_mode {round_mode}>"),
    ).result


def where(condition: ir.Value, x: ir.Value, y: ir.Value) -> ir.Value:
    values = (condition, x, y)
    shapes = tuple(shape_of(v) for v in values)
    if x.type.element_type != y.type.element_type:
        raise ValueError("where data operands must have identical dtype")
    mask_type = condition.type.element_type
    if not isinstance(mask_type, ir.IntegerType) or mask_type.width != 8:
        raise ValueError("where condition must be an 8-bit integer mask (zero=false, nonzero=true)")
    rank = max(map(len, shapes))
    padded = tuple((1,) * (rank - len(s)) + s for s in shapes)
    output = tuple(max(dims) for dims in zip(*padded))
    if any(any(d not in (1, target) for d in dims) for dims, target in zip(zip(*padded), output)):
        raise ValueError("incompatible where broadcast shapes")
    condition, x, y = tuple(reshape(v, s) if len(v.type.shape) != rank else v for v, s in zip(values, padded))
    hmir.register_dialect(ir.Context.current)
    if condition.type.element_type != ir.IntegerType.get_signless(8):
        condition = hmir.CastOp(ir.RankedTensorType.get(padded[0], ir.IntegerType.get_signless(8)), condition).result
    return hmir.WhereOp(ir.RankedTensorType.get(output, x.type.element_type), condition, x, y).result


def lower_concat(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.tensor import concat

    return concat(values, self.dim)


def lower_cast(self, x: ir.Value) -> ir.Value:
    from ...ops.tensor import cast

    return cast(x, self.dtype, round_mode=self.round_mode)


def lower_where(self, condition: ir.Value, x: ir.Value, y: ir.Value) -> ir.Value:
    from ...ops.tensor import where

    return where(condition, x, y)
