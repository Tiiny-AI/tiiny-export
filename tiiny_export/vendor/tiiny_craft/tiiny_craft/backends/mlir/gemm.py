"""MLIR implementations for gemm operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmcc, hmir, xh2

from ...ir.tensor import f16_shape, transpose
from ...ops.binary import _binary
from ...ops.matmul import MatMul


def lower_gemm(self, a: ir.Value, b: ir.Value, c: ir.Value | None = None) -> ir.Value:
    left, right = f16_shape(a), f16_shape(b)
    if len(left) != 2 or len(right) != 2:
        raise ValueError("Gemm requires rank-two A and B")
    output = (left[1] if self.trans_a else left[0], right[0] if self.trans_b else right[1])
    use_bias = c is not None and abs(self.beta) > 1e-5
    if use_bias:
        bias = f16_shape(c)
        if len(bias) > 2 or any(x != 1 and x != y for x, y in zip((1,) * (2 - len(bias)) + bias, output)):
            raise ValueError("Gemm C must broadcast to the matrix output without expanding it")
    if self.precision is None:
        a = transpose(a, (1, 0)) if self.trans_a else a
        b = transpose(b, (1, 0)) if self.trans_b else b
        result = xh2.MatmulOp(
            ir.RankedTensorType.get(output, ir.F16Type.get()),
            a,
            b,
            bfp=hmcc.Pack.G32E8,
        ).result
    else:
        result = MatMul(self.trans_a, self.trans_b, self.precision)(a, b)
    if abs(self.alpha - 1) > 1e-5:
        result = _binary(result, self.alpha, hmir.BinaryType.Mul, broadcast=True, saturate=False)
    if use_bias:
        bias = (
            c
            if abs(self.beta - 1) <= 1e-5
            else _binary(c, self.beta, hmir.BinaryType.Mul, broadcast=True, saturate=False)
        )
        result = _binary(result, bias, hmir.BinaryType.Add, broadcast=True, saturate=False)
    return result
