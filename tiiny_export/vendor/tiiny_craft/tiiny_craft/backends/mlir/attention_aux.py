"""MLIR implementations for attention_aux operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import f16_shape
from ...ops.binary import _prepare_operands


def masked_add(x: ir.Value, mask: ir.Value) -> ir.Value:
    """QMaskedAdd export: two XH2 FP16 additions with frontend saturation."""

    f16_shape(x)
    operands = _prepare_operands(x, mask, broadcast=True)
    output = ir.RankedTensorType.get(operands.shape, x.type.element_type)
    first = hmir.BinaryOp(output, operands.lhs, operands.rhs, hmir.BinaryType.Add, saturate=True).result
    return hmir.BinaryOp(output, first, operands.rhs, hmir.BinaryType.Add, saturate=True).result


def lower_masked_add(self, x: ir.Value, mask: ir.Value) -> ir.Value:
    from ...ops.attention_aux import masked_add

    return masked_add(x, mask)


def lower_sinks_softmax(self, x: ir.Value, sinks: ir.Value | None = None) -> ir.Value:
    from ...ops.attention_aux import sinks_softmax

    return sinks_softmax(x, self.dim, sinks, saturate=self.saturate)
