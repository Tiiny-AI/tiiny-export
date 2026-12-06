"""MLIR implementations for dynamic_slice operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.tensor import _axis


def lower_dynamic_slice(self, x: ir.Value, starts: ir.Value) -> ir.Value:

    shape = shape_of(x)
    axes = tuple(_axis(axis, len(shape)) for axis in self.axes)
    if len(set(axes)) != len(axes):
        raise ValueError("DynamicSlice axes must be unique")
    if shape_of(starts) != (len(axes),) or starts.type.element_type != ir.IntegerType.get_signed(32):
        raise ValueError("DynamicSlice starts must be an INT32 vector with one entry per axis")
    spans = tuple((length - 1) * abs(step) + 1 for length, step in zip(self.valid_length, self.steps, strict=True))
    output = list(shape)
    for axis, length, span in zip(axes, self.valid_length, spans, strict=True):
        if span > shape[axis]:
            raise ValueError("DynamicSlice strided window exceeds input dimension")
        output[axis] = length
    hmir.register_dialect(ir.Context.current)
    return hmir.DynamicSliceOp(
        ir.RankedTensorType.get(output, x.type.element_type),
        x,
        starts,
        ir.DenseI64ArrayAttr.get(axes),
        ir.DenseI64ArrayAttr.get(spans),
        ir.DenseI64ArrayAttr.get(self.steps),
    ).result
