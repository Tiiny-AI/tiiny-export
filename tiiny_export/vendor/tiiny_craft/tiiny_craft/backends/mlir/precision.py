"""Compiler weight representation and packing for precision."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape


def lower_hmfp(self, value: ir.Value, *, weight: bool, axis: int) -> ir.Value:
    shape = f16_shape(value)
    if not -len(shape) <= axis < len(shape):
        raise ValueError(f"invalid packing axis {axis} for {shape}")
    if shape[axis] % 64:
        raise ValueError("explicit HMFP requires a producer-aligned packing axis divisible by 64")
    bits = self.weight_bits if weight else self.activation_bits
    output = ir.RankedTensorType.get(shape, ir.IntegerType.get_signed(bits), ir.Attribute.parse("#hmcc<ti pack=g32e8>"))
    return xh2.BfpCastOp(output, value, ir.Attribute.parse("#hmcc<bfp g32e8>"), axis=axis).result
