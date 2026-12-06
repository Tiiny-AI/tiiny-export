"""Compiler weight representation and packing for policy."""

from __future__ import annotations

from mlir_hmcc import ir


def lower_activation(self, value: ir.Value, *, axis: int = -1) -> ir.Value:
    """Map SEFP8/16 to native G32E8 storage, which groups 64 logical mantissas.

    At the default eight bits, packed bytes match the source CPU SEFP8 reference;
    this does not establish CUDA, TE accumulation or device equivalence.
    """
    from mlir_hmcc import ir
    from mlir_hmcc.dialects import xh2

    from ...ir.tensor import f16_shape

    shape = f16_shape(value)
    if type(axis) is not int or not -len(shape) <= axis < len(shape):
        raise ValueError("SEFP packing axis must be an integer within tensor rank")
    if shape[axis] % self.nshare:
        raise ValueError("SEFP requires a producer-aligned packing axis divisible by 64")
    output = ir.RankedTensorType.get(
        shape, ir.IntegerType.get_signed(self.bits), ir.Attribute.parse("#hmcc<ti pack=g32e8>")
    )
    return xh2.BfpCastOp(output, value, ir.Attribute.parse("#hmcc<bfp g32e8>"), axis=axis).result
