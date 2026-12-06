"""Floating reference reductions with explicit axis and result dtype contracts."""

import torch

from ...ops.reduction import Reduce
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(Reduce.__call__)
def execute_reduce(context: Session, operator: Reduce, x: torch.Tensor) -> torch.Tensor:
    rank = x.ndim
    dims = tuple(range(rank)) if operator.dim is None else operator.dim
    if any(not -rank <= dim < rank for dim in dims):
        raise ValueError("reduction dim is out of range")
    axes = tuple(sorted(dim % rank for dim in dims))
    if len(set(axes)) != len(axes):
        raise ValueError("reduction axes must not repeat")
    floating = x.is_floating_point()
    if not floating and x.dtype not in (torch.int8, torch.int16, torch.int32):
        raise TypeError("Reduce supports floating or signed INT8/16/32 inputs")
    if operator.kind == "sum":
        if floating:
            if operator.dtype not in ("float16", "float32"):
                raise TypeError("floating sum requires FP16/FP32 output")
            dtype = torch.float32 if operator.dtype == "float32" else x.dtype
        else:
            dtype = getattr(torch, operator.dtype)
            if not operator.dtype.startswith("int") or torch.iinfo(dtype).bits < torch.iinfo(x.dtype).bits:
                raise ValueError("integer sum requires an integer output dtype at least as wide as input")
    elif not floating and operator.kind not in ("max", "min", "argmax", "argmin"):
        raise TypeError("this reduction requires floating input")
    else:
        dtype = x.dtype
    # BF16 and FP16 reductions accumulate before the single output rounding.
    value = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
    if operator.kind in ("argmax", "argmin"):
        function = torch.argmax if operator.kind == "argmax" else torch.argmin
        return function(value, dim=axes[0], keepdim=operator.keepdim).to(torch.int32)
    if operator.kind == "prod":
        for axis in reversed(axes):
            value = value.prod(dim=axis, keepdim=operator.keepdim)
    else:
        function = {
            "sum": torch.sum,
            "mean": torch.mean,
            "max": torch.amax,
            "min": torch.amin,
            "squaremean": torch.mean,
        }[operator.kind]
        value = function(value.square() if operator.kind == "squaremean" else value, dim=axes, keepdim=operator.keepdim)
    if operator.saturate:
        if dtype == torch.float16:
            value = value.clamp(-65504, 65504)
        elif not floating:
            limits = torch.iinfo(dtype)
            value = value.clamp(limits.min, limits.max)
    return value.to(dtype)
