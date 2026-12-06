"""Compiler weight representation and packing for sefp."""

from __future__ import annotations

from mlir_hmcc import ir


def lower_sefp(self) -> ir.Value:
    from mlir_hmcc.dialects import hmint, xh2

    from ...ir.tensor import reshape

    K, N = self.source_shape
    groups = K // 64
    mantissa = reshape(self.mantissa, (K, N))
    exponent = reshape(self.exponent, (groups, N))
    hmint.register_dialect(ir.Context.current)
    exponent = hmint.WeightTransformOp(
        ir.RankedTensorType.get((groups, N), ir.IntegerType.get_unsigned(8)),
        exponent,
        ir.Attribute.parse("#hmint<quantized_weight_transform_kind sefp_signed_exponent_to_biased_uint8>"),
    ).result
    output = ir.RankedTensorType.get((K, N), ir.IntegerType.get_signed(8), ir.Attribute.parse("#hmcc<ti pack=g32e8>"))
    return xh2.BfpPackOp(
        output,
        mantissa,
        exponent,
        allow_exp_overwrite_mantissa=True,
    ).result
