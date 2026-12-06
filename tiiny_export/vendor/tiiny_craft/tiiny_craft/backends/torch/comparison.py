"""Torch comparisons with the frontend's INT8 mask and operand contracts."""

from __future__ import annotations

import math

import torch

from ...ops.comparison import _compare
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_compare)
def execute_compare(
    context: Session,
    lhs: torch.Tensor | int | float,
    rhs: torch.Tensor | int | float,
    kind: str,
    *,
    broadcast: bool,
) -> torch.Tensor:
    del context
    tensor = lhs if isinstance(lhs, torch.Tensor) else rhs
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("at least one operand must be a tensor")
    if type(broadcast) is not bool:
        raise TypeError("broadcast must be a bool")
    for value in (lhs, rhs):
        if isinstance(value, torch.Tensor):
            if value.dtype != tensor.dtype:
                raise ValueError("binary operands must have identical element types")
            if value.device != tensor.device:
                raise ValueError("binary operands must be on the same device")
        else:
            if type(value) not in (int, float):
                raise TypeError("comparison scalar must be an int or float")
            limits = torch.finfo(tensor.dtype) if tensor.is_floating_point() else torch.iinfo(tensor.dtype)
            if not math.isfinite(value) or not limits.min <= value <= limits.max:
                raise ValueError("comparison scalar is outside the operand dtype range")
            if not tensor.is_floating_point() and type(value) is not int:
                raise TypeError("integer operands require integer constants")
    lhs = torch.as_tensor(lhs, dtype=tensor.dtype, device=tensor.device)
    rhs = torch.as_tensor(rhs, dtype=tensor.dtype, device=tensor.device)
    if not broadcast and lhs.shape != rhs.shape:
        raise ValueError("binary operands require identical tensor types")
    operation = {"eq": torch.eq, "ne": torch.ne, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge}[kind]
    return operation(lhs, rhs).to(torch.int8)
