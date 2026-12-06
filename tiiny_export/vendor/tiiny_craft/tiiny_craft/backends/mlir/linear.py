"""MLIR implementations for linear operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, transpose
from ...ops._validation import _bias
from ...ops.ssfp_linear import SSFPLinear
from ...weights.policy import QuantizationPolicy
from ...weights.specs import Weight, resolve_weight
from ...weights.ssfp import SSFPLinearWeights


def lower_linear(
    self, x: ir.Value, weight: ir.Value | Weight | SSFPLinearWeights, bias: ir.Value | Weight | None = None
) -> ir.Value:
    if isinstance(self.precision, QuantizationPolicy):
        if not isinstance(weight, SSFPLinearWeights) or bias is not None:
            raise TypeError("SSFP Linear requires SSFPLinearWeights with bias inside the structure")
        return SSFPLinear(
            self.in_features,
            self.out_features,
            self.precision.weights.bits,
            activation_bits=self.precision.activations.bits,
        )(x, weight)
    if isinstance(weight, SSFPLinearWeights):
        raise TypeError("SSFPLinearWeights requires a QuantizationPolicy")
    weight = resolve_weight(weight)
    shape = f16_shape(x)
    if shape[-1] != self.in_features or f16_shape(weight) != (self.out_features, self.in_features):
        raise ValueError("Linear expects [..., in_features] and weight [out_features, in_features]")
    bias = resolve_weight(bias) if bias is not None else None
    _bias(bias, self.out_features)
    weight = transpose(weight, (1, 0))
    bfp = None
    if self.precision is not None:
        x = self.precision.pack(x, weight=False, axis=-1)
        weight = self.precision.pack(weight, weight=True, axis=-2)
        bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    if bias is None:
        # HMKL's native Linear interpreter requires the bias operand even though ODS marks it optional.
        hmir.register_dialect(ir.Context.current)
        bias_type = ir.RankedTensorType.get((self.out_features,), ir.F16Type.get())
        zero = ir.DenseElementsAttr.get_splat(bias_type, ir.FloatAttr.get(ir.F16Type.get(), 0))
        bias = hmir.ConstantOp(bias_type, zero).result
    output = ir.RankedTensorType.get((*shape[:-1], self.out_features), ir.F16Type.get())
    return xh2.LinearOp(output, x, weight, bias=bias, bfp=bfp).result
