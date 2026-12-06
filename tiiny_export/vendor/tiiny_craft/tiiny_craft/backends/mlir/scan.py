"""MLIR implementations for scan operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.tensor import _axis


def cumsum(x: ir.Value, dim: int, *, exclusive: bool = False, reverse: bool = False, saturate: bool = True) -> ir.Value:
    """Prefix sum preserving dtype; integer overflow wraps as in the ONNX ABI."""
    shape = shape_of(x)
    axis = _axis(dim, len(shape))
    if any(type(flag) is not bool for flag in (exclusive, reverse, saturate)):
        raise TypeError("exclusive, reverse and saturate must be bool")
    element = x.type.element_type
    if element not in (
        ir.F16Type.get(),
        ir.F32Type.get(),
        ir.IntegerType.get_signed(8),
        ir.IntegerType.get_signed(16),
        ir.IntegerType.get_signed(32),
    ):
        raise ValueError("CumSum supports FP16, FP32 and signed INT8/16/32")
    hmir.register_dialect(ir.Context.current)
    return hmir.CumSumOp(x.type, x, axis, exclusive=exclusive, reverse=reverse, saturate=saturate).result


def lower_cum_sum(self, x: ir.Value) -> ir.Value:
    from ...ops.scan import cumsum

    return cumsum(x, self.dim, exclusive=self.exclusive, reverse=self.reverse, saturate=self.saturate)
