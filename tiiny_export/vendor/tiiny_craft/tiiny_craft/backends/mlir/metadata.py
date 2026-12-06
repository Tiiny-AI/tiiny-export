"""MLIR implementations for metadata operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir

from ...ir.tensor import shape_of
from ...ops.tensor import DType as TensorDType


def dtype(x: ir.Value) -> TensorDType:
    shape_of(x)
    element = x.type.element_type
    if element == ir.F16Type.get():
        return "float16"
    if element == ir.F32Type.get():
        return "float32"
    if element == ir.IntegerType.get_signed(8):
        return "int8"
    if element == ir.IntegerType.get_signed(16):
        return "int16"
    if element == ir.IntegerType.get_signed(32):
        return "int32"
    raise ValueError("metadata dtype supports FP16/FP32 and signed INT8/16/32")


def lower_shape(self, x: ir.Value) -> tuple[int, ...]:
    from ...ops.metadata import shape

    return shape(x)


def lower_size(self, x: ir.Value) -> tuple[int, ...] | int:
    from ...ops.metadata import size

    return size(x, self.dim)


def lower_d_type(self, x: ir.Value) -> TensorDType:
    from ...ops.metadata import dtype

    return dtype(x)


def lower_type_as(self, x: ir.Value, other: ir.Value) -> ir.Value:
    from ...ops.metadata import type_as

    return type_as(x, other)


def lower_ones_like(self, x: ir.Value, *, dtype: TensorDType | None = None) -> ir.Value:
    from ...ops.metadata import ones_like

    return ones_like(x, dtype=dtype)


def lower_zeros_like(self, x: ir.Value, *, dtype: TensorDType | None = None) -> ir.Value:
    from ...ops.metadata import zeros_like

    return zeros_like(x, dtype=dtype)
