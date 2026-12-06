"""MLIR implementations for matmul operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, reshape, transpose
from ...ops.binary import _binary
from ...weights import HMFP
from ...weights.policy import ActivationQuantization
from ...weights.sefp import SEFPWeightOperands


def _double_quant_matmul(a: ir.Value, b: ir.Value, output: ir.Type, precision: HMFP) -> ir.Value:
    """XH2 frontend residual terms, with non-saturating sequential accumulation."""
    bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    qa = precision.pack(a, weight=False, axis=-1)
    qb = precision.pack(b, weight=True, axis=-2)
    restored_a = xh2.BfpCastOp(a.type, qa, bfp, axis=-1).result
    restored_b = xh2.BfpCastOp(b.type, qb, bfp, axis=-2).result
    residual_a = _binary(a, restored_a, hmir.BinaryType.Sub, broadcast=False, saturate=False)
    residual_b = _binary(b, restored_b, hmir.BinaryType.Sub, broadcast=False, saturate=False)
    ea = precision.pack(residual_a, weight=False, axis=-1)
    eb = precision.pack(residual_b, weight=True, axis=-2)
    main = xh2.MatmulOp(output, qa, qb, bfp=bfp).result
    right = xh2.MatmulOp(output, qa, eb, bfp=bfp).result
    left = xh2.MatmulOp(output, ea, qb, bfp=bfp).result
    both = xh2.MatmulOp(output, ea, eb, bfp=bfp).result
    result = _binary(main, right, hmir.BinaryType.Add, broadcast=False, saturate=False)
    result = _binary(result, left, hmir.BinaryType.Add, broadcast=False, saturate=False)
    return _binary(result, both, hmir.BinaryType.Add, broadcast=False, saturate=False)


def lower_mat_mul(self, a: ir.Value, b: ir.Value) -> ir.Value:

    left, right = f16_shape(a), f16_shape(b)
    if min(len(left), len(right)) < 2:
        raise ValueError("MatMul requires rank >= 2 operands")
    if self.transpose_a:
        a = transpose(a, (*range(len(left) - 2), len(left) - 1, len(left) - 2))
    if self.transpose_b:
        b = transpose(b, (*range(len(right) - 2), len(right) - 1, len(right) - 2))
    left, right = f16_shape(a), f16_shape(b)
    rank = max(len(left), len(right))
    left, right = (1,) * (rank - len(left)) + left, (1,) * (rank - len(right)) + right
    if left[-1] != right[-2] or any(x != y and x != 1 and y != 1 for x, y in zip(left[:-2], right[:-2])):
        raise ValueError("MatMul inner dimensions or batch dimensions are incompatible")
    if len(a.type.shape) != rank:
        a = reshape(a, left)
    if len(b.type.shape) != rank:
        b = reshape(b, right)
    output = (*tuple(max(x, y) for x, y in zip(left[:-2], right[:-2])), left[-2], right[-1])
    output_type = ir.RankedTensorType.get(output, ir.F16Type.get())
    if self.double_quant:
        assert isinstance(self.precision, HMFP)
        return _double_quant_matmul(a, b, output_type, self.precision)
    # The XH2 MatMul frontend sets G32E8 even for unpacked FP16 operands.
    bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    if self.precision is not None:
        a = self.precision.pack(a, weight=False, axis=-1)
        b = self.precision.pack(b, weight=True, axis=-2)
    return xh2.MatmulOp(output_type, a, b, bfp=bfp).result


def lower_mat_mul_sefp(self, a: ir.Value, weight: SEFPWeightOperands) -> ir.Value:
    shape = f16_shape(a)
    if self.transpose_a:
        if len(shape) < 2:
            raise ValueError("MatMulSEFP requires rank >= 2")
        a = transpose(a, (*range(len(shape) - 2), len(shape) - 1, len(shape) - 2))
        shape = f16_shape(a)
    K, N = weight.source_shape
    if shape[-1] != K:
        raise ValueError("MatMulSEFP inner dimensions are incompatible")
    output = ir.RankedTensorType.get((*shape[:-1], N), ir.F16Type.get())
    packed_a = ActivationQuantization().pack(a, axis=-1)
    packed_b = weight.pack()
    return xh2.MatmulOp(
        output,
        packed_a,
        packed_b,
        bfp=ir.Attribute.parse("#hmcc<bfp g32e8>"),
    ).result


def lower_group_mat_mul(self, a: ir.Value, b: ir.Value) -> ir.Value:
    from ...ops.matmul import MatMul

    if self.groups == 1:
        return MatMul(precision=self.precision, double_quant=self.double_quant)(a, b)
    left, right = f16_shape(a), f16_shape(b)
    if min(len(left), len(right)) < 3:
        raise ValueError("GroupMatMul groups>1 requires rank >= 3 operands")
    if left[-3] != self.groups * right[-3]:
        raise ValueError("GroupMatMul requires A[-3] == groups * B[-3]")
    a = reshape(a, (*left[:-3], right[-3], self.groups, *left[-2:]))
    b = reshape(b, (*right[:-3], right[-3], 1, *right[-2:]))
    result = MatMul(precision=self.precision, double_quant=self.double_quant)(a, b)
    shape = f16_shape(result)
    return reshape(result, (*shape[:-4], shape[-4] * shape[-3], *shape[-2:]))
