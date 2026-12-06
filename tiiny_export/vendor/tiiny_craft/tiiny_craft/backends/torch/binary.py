"""Torch implementations for binary operator declarations."""

from __future__ import annotations

import operator

import torch

from ...ops.binary import _binary
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight


@register(_binary)
def execute_binary(
    context: Session,
    lhs: torch.Tensor | WeightRef | Weight | int | float,
    rhs: torch.Tensor | WeightRef | Weight | int | float,
    operation: str,
    *,
    broadcast: bool,
    saturate: bool | None = None,
) -> torch.Tensor:
    for value, left in ((lhs, True), (rhs, False)):
        if isinstance(value, (WeightRef, Weight)):
            dtype_name = value.binding.spec.dtype if isinstance(value, WeightRef) else value.dtype
            dtype = (context.dtype or torch.float32) if dtype_name.startswith("float") else getattr(torch, dtype_name)
            with context.acquire(value, dtype) as tensor:
                return execute_binary(
                    context,
                    tensor if left else lhs,
                    rhs if left else tensor,
                    operation,
                    broadcast=broadcast,
                    saturate=saturate,
                )
    tensor = lhs if isinstance(lhs, torch.Tensor) else rhs
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("at least one operand must be a tensor")
    if type(broadcast) is not bool:
        raise TypeError("broadcast must be a bool")
    if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor) and (lhs.dtype != rhs.dtype):
        raise ValueError("binary operands must have identical element types")
    if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor) and (lhs.device != rhs.device):
        raise ValueError("binary operands must be on the same device")
    original_lhs, original_rhs = lhs, rhs
    floating_scalar = type(lhs) is float or type(rhs) is float
    lhs = torch.as_tensor(lhs, dtype=tensor.dtype, device=tensor.device)
    rhs = torch.as_tensor(rhs, dtype=tensor.dtype, device=tensor.device)
    if not broadcast and lhs.shape != rhs.shape:
        raise ValueError("binary operands require identical tensor types")
    functions = {
        "Add": torch.add,
        "Sub": torch.sub,
        "Mul": torch.mul,
        "Div": torch.div,
        "Mod": torch.remainder if tensor.is_floating_point() else torch.fmod,
        "Max": torch.maximum,
        "Min": torch.minimum,
    }
    scalar_functions = {
        "Add": operator.add,
        "Sub": operator.sub,
        "Mul": operator.mul,
        "Div": operator.truediv,
        "Mod": operator.mod,
    }
    if floating_scalar and tensor.is_floating_point() and operation in scalar_functions:
        # Retain Torch's Python-scalar arithmetic. In particular, materializing
        # sqrt-like BF16 multipliers first introduces an extra rounding step.
        result = scalar_functions[operation](original_lhs, original_rhs)
    else:
        result = (
            torch.div(lhs, rhs, rounding_mode="trunc")
            if operation == "Div" and (not tensor.is_floating_point())
            else functions[operation](lhs, rhs)
        )
    if tensor.dtype == torch.float16 and saturate is not False:
        result = result.clamp(-65504, 65504)
    return result.to(tensor.dtype)
