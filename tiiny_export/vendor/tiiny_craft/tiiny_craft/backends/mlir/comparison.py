"""MLIR implementations for comparison operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.binary import _prepare_operands


def _compare(lhs: ir.Value | int | float, rhs: ir.Value | int | float, kind: str, *, broadcast: bool) -> ir.Value:
    operands = _prepare_operands(lhs, rhs, broadcast=broadcast)
    output = ir.RankedTensorType.get(operands.shape, ir.IntegerType.get_signed(8))
    return hmir.CmpOp(output, operands.lhs, operands.rhs, ir.Attribute.parse(f"#hmir<cmp {kind}>")).result
