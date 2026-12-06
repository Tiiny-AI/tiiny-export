"""Torch implementations for tensor operator declarations."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...ir.tensor import shape_of
from ...ops.shape import Expand, expand
from ...ops.tensor import Cast, Gather, Slice, _axis, cast, concat, where
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight


@register(where)
def execute_where(context: Session, condition: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    del context
    if condition.dtype != torch.int8:
        raise ValueError("where condition must be an 8-bit integer mask")
    if x.dtype != y.dtype:
        raise ValueError("where data operands must have identical dtype")
    if condition.device != x.device or x.device != y.device:
        raise ValueError("where operands must be on the same device")
    return torch.where(condition != 0, x, y)


@register(Gather.__call__)
def execute_gather(context: Session, self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    from ...ops.tensor import _axis

    if isinstance(x, (WeightRef, Weight)):
        with context.acquire(x, context.dtype or torch.float32) as table:
            return execute_gather(context, self, table, indices)
    shape = shape_of(x)

    axis = _axis(self.dim, len(shape))
    if indices.dtype != torch.int32 or indices.device != x.device:
        raise ValueError("Gather requires in-bounds nonnegative INT32 indices")
    context.check((indices >= 0) & (indices < shape[axis]), "Gather indices are out of bounds")
    result = torch.index_select(x, axis, indices.reshape(-1).long().clamp(0, shape[axis] - 1))
    return result.reshape((*shape[:axis], *indices.shape, *shape[axis + 1 :]))


@register(Slice.__call__)
def execute_slice(context: Session, operator: Slice, x: torch.Tensor | WeightRef | Weight) -> torch.Tensor:
    if isinstance(x, (WeightRef, Weight)):
        dtype_name = x.binding.spec.dtype if isinstance(x, WeightRef) else x.dtype
        dtype = (context.dtype or torch.float32) if dtype_name.startswith("float") else getattr(torch, dtype_name)
        with context.acquire(x, dtype) as tensor:
            return execute_slice(context, operator, tensor).clone()
    axis = _axis(operator.dim, x.ndim)
    indices = [slice(None)] * x.ndim
    indices[axis] = slice(operator.start, operator.stop, operator.step)
    result = x[tuple(indices)]
    if not result.numel():
        raise ValueError("Slice does not support empty output")
    return result


@register(concat)
def execute_concat(context: Session, values: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    if not values:
        raise ValueError("concat requires at least one tensor")
    if any(value.device != values[0].device or value.dtype != values[0].dtype for value in values):
        raise ValueError("concat requires matching device and dtype")
    return torch.cat(tuple(values), dim=_axis(dim, values[0].ndim))


@register(cast)
def execute_cast(context: Session, x: torch.Tensor, dtype: str, *, round_mode: str | None = None) -> torch.Tensor:
    if dtype not in ("float16", "float32", "int8", "int16", "int32"):
        raise ValueError("unsupported cast dtype")
    if round_mode not in (None, "rne", "rtz", "rnu"):
        raise ValueError("cast round_mode must be rne, rtz, rnu or None")
    if round_mode == "rnu" and (x.dtype != torch.float32 or dtype != "float16"):
        raise ValueError("cast round_mode rnu only supports FP32 to FP16")
    # Logical FP16 activations follow the session precision, as do weights and reductions.
    target = (context.dtype or torch.float16) if dtype == "float16" else getattr(torch, dtype)
    if target == x.dtype:
        return x
    if not dtype.startswith("float") and x.is_floating_point():
        x = torch.round(x) if round_mode == "rne" else torch.trunc(x)
    result = x.to(target)
    if x.is_floating_point() and target in (torch.float16, torch.bfloat16) and round_mode in ("rtz", "rnu"):
        if round_mode == "rtz":
            towards_zero = torch.nextafter(result, torch.zeros_like(result))
            result = torch.where(result.float().abs() > x.float().abs(), towards_zero, result)
        else:
            lower = torch.where(
                result.float() > x, torch.nextafter(result, torch.full_like(result, -torch.inf)), result
            )
            upper = torch.nextafter(lower, torch.full_like(lower, torch.inf))
            maximum = torch.full((), torch.finfo(target).max, dtype=target, device=x.device)
            boundary = maximum.double() * 2 - torch.nextafter(maximum, torch.zeros_like(maximum)).double()
            lower64 = torch.where(torch.isneginf(lower), -boundary, lower.double())
            upper64 = torch.where(torch.isposinf(upper), boundary, upper.double())
            midpoint = (lower64 + upper64) * 0.5
            result = torch.where(torch.isfinite(x) & (x.double() == midpoint), upper, result)
    return result


@register(Cast.__call__)
def execute_cast_operator(context: Session, operator: Cast, x: torch.Tensor) -> torch.Tensor:
    return execute_cast(context, x, operator.dtype, round_mode=operator.round_mode)


@register(expand)
def execute_expand(context: Session, x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    target = tuple(shape)
    if len(target) < x.ndim or any(type(d) is not int or d <= 0 for d in target):
        raise ValueError("expand requires positive target dimensions and rank >= input rank")
    padded = (1,) * (len(target) - x.ndim) + tuple(x.shape)
    if any(a != b and a != 1 for a, b in zip(padded, target, strict=True)):
        raise ValueError("expand can only enlarge singleton dimensions")
    return x.expand(target)


@register(Expand.__call__)
def execute_expand_operator(context: Session, operator: Expand, x: torch.Tensor) -> torch.Tensor:
    return execute_expand(context, x, operator.shape)
