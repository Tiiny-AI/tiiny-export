"""MLIR implementations for reduction operator declarations."""

from __future__ import annotations

from typing import Literal

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, shape_of


ReduceKind = Literal["sum", "mean", "max", "min", "prod", "squaremean", "argmax", "argmin"]
Axes = int | tuple[int, ...] | None


def lower_reduce(self, x: ir.Value) -> ir.Value:
    shape = shape_of(x)
    input_element = x.type.element_type
    integer_input = input_element in (
        ir.IntegerType.get_signed(8),
        ir.IntegerType.get_signed(16),
        ir.IntegerType.get_signed(32),
    )
    if self.kind == "sum":
        if integer_input:
            if not self.dtype.startswith("int"):
                raise TypeError("integer sum requires an explicit integer dtype, not FP16/FP32")
            if int(self.dtype[3:]) < input_element.width:
                raise ValueError("integer sum output dtype must not be narrower than input")
        elif input_element != ir.F16Type.get() or self.dtype not in ("float16", "float32"):
            raise TypeError("floating sum requires FP16 input and FP16/FP32 output")
    elif input_element != ir.F16Type.get() and not (integer_input and self.kind in ("max", "min", "argmax", "argmin")):
        raise TypeError("Reduce requires FP16, or signed INT8/16/32 for max/min/argmax/argmin")
    rank = len(shape)
    dims = tuple(range(rank)) if self.dim is None else self.dim
    if any(not -rank <= d < rank for d in dims):
        raise ValueError("reduction dim is out of range")
    axes = tuple(sorted(d % rank for d in dims))
    if len(set(axes)) != len(axes):
        raise ValueError("reduction axes must not repeat")
    output_shape = (
        tuple(1 if i in axes else s for i, s in enumerate(shape))
        if self.keepdim
        else tuple(s for i, s in enumerate(shape) if i not in axes)
    )
    element = (
        ir.IntegerType.get_signed(32)
        if self.kind in ("argmax", "argmin")
        else (
            ir.IntegerType.get_signed(int(self.dtype[3:]))
            if self.kind == "sum" and integer_input
            else (ir.F32Type.get() if self.dtype == "float32" else input_element)
        )
    )
    return xh2.ReduceOp(
        ir.RankedTensorType.get(output_shape, element),
        x,
        axes,
        ir.Attribute.parse(f"#hmcc<reduce {self.kind}>"),
        keep_dim=self.keepdim,
        saturate=self.saturate,
    ).result


def reduce_l2(x: ir.Value, dim: Axes = None, *, keepdim: bool = False, saturate: bool = True) -> ir.Value:
    from mlir_hmcc.dialects import hmir

    from ...ops.activation import sqrt
    from ...ops.binary import _binary
    from ...ops.reduction import Reduce

    reduction = Reduce("sum", dim, keepdim=True, saturate=saturate)
    squared = _binary(x, x, hmir.BinaryType.Mul, broadcast=False, saturate=saturate)
    result = sqrt(reduction(squared))
    if type(keepdim) is not bool:
        raise TypeError("keepdim must be bool")
    if keepdim:
        return result
    shape = f16_shape(x)
    axes = tuple(range(len(shape))) if reduction.dim is None else tuple(d % len(shape) for d in reduction.dim)
    output = tuple(s for i, s in enumerate(shape) if i not in axes)
    hmir.register_dialect(ir.Context.current)
    return hmir.ReshapeOp(ir.RankedTensorType.get(output, ir.F16Type.get()), result, output).result
