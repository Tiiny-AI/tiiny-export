"""Tensor literals and static creation on the Session device."""

import numpy as np
import tiiny_ir as tir
import torch

from ...constants import DerivedConstant
from ...ops.constant import constant, derived_constant
from ...ops.creation import arange, full
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight


@register(constant)
def execute_constant(context: Session, value: np.ndarray | Weight | WeightRef) -> torch.Tensor:
    if isinstance(value, WeightRef):
        dtype_name = value.binding.spec.dtype
        dtype = (context.dtype or torch.float32) if dtype_name.startswith("float") else getattr(torch, dtype_name)
        with context.acquire(value, dtype) as tensor:
            return tensor
    if isinstance(value, Weight):
        dtype = (context.dtype or torch.float32) if value.dtype.startswith("float") else getattr(torch, value.dtype)
        with context.materializer.acquire(value, dtype) as tensor:
            return tensor
    if not isinstance(value, np.ndarray) or not value.size:
        raise TypeError("literal constants require a nonempty NumPy array")
    if value.dtype not in tuple(np.dtype(name) for name in ("float16", "float32", "int8", "int16", "int32")):
        raise ValueError("unsupported literal dtype")
    return context.materializer.literal(value)


@register(derived_constant)
def execute_derived_constant(context: Session, declaration: DerivedConstant) -> torch.Tensor:
    recipe = declaration.recipe()
    reference = WeightRef(tir.ConstantBinding(declaration.name, recipe.source_spec, recipe), declaration.build_logical)
    dtype = (
        context.dtype or torch.float32 if declaration.dtype.startswith("float") else getattr(torch, declaration.dtype)
    )
    with context.acquire(reference, dtype) as value:
        return value


@register(full)
def execute_full(context: Session, shape: tuple[int, ...], value: int | float, dtype: str = "float32") -> torch.Tensor:
    shape = tuple(shape)
    if not shape or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("full requires nonempty positive static dimensions")
    if dtype not in ("float16", "float32", "int8", "int16", "int32"):
        raise ValueError("unsupported full dtype")
    target = getattr(torch, dtype)
    if target.is_floating_point:
        target = context.dtype or target
    elif type(value) is not int or not torch.iinfo(target).min <= value <= torch.iinfo(target).max:
        raise ValueError("integer full value is outside its dtype range")
    return torch.full(shape, value, device=context.device, dtype=target)


@register(arange)
def execute_arange(
    context: Session,
    start: int | float,
    end: int | float | None = None,
    step: int | float = 1,
    *,
    dtype: str | None = None,
) -> torch.Tensor:
    if end is None:
        start, end = 0, start
    if step == 0 or (end - start) * step <= 0:
        raise ValueError("arange requires a nonempty range and a correctly directed step")
    dtype = dtype or ("int32" if all(type(value) is int for value in (start, end, step)) else "float32")
    target = getattr(torch, dtype)
    if target.is_floating_point:
        target = context.dtype or target
    return torch.arange(start, end, step, device=context.device, dtype=target)
