"""Torch implementations for matmul operator declarations."""

from __future__ import annotations

import torch

from ...ir.tensor import f16_shape, reshape
from ...ops.matmul import GroupMatMul, MatMul
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(MatMul.__call__)
def execute_mat_mul(context: Session, self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

    if self.transpose_a:
        a = a.transpose(-1, -2)
    if self.transpose_b:
        b = b.transpose(-1, -2)
    if a.dtype != b.dtype and a.is_floating_point() and b.is_floating_point():
        # Reference softmax keeps FP32 probabilities; projections follow Session dtype.
        dtype = context.dtype or b.dtype
        a, b = a.to(dtype), b.to(dtype)
    return torch.matmul(a, b)


@register(GroupMatMul.__call__)
def execute_group_mat_mul(context: Session, self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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
