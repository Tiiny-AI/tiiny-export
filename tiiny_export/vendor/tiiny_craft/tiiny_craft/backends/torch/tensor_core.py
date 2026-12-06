"""Torch implementations for _tensor operator declarations."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

import torch

from ...ops.tensor_core import f16_shape, reshape, shape_of, silu, transpose
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(shape_of)
def execute_shape_of(context: Session, value: torch.Tensor) -> tuple[int, ...]:
    from ...runtime.weights import WeightRef

    if isinstance(value, WeightRef):
        return value.binding.spec.shape
    return tuple(value.shape)


@register(f16_shape)
def execute_f16_shape(context: Session, value: torch.Tensor) -> tuple[int, ...]:
    from ...ops.tensor_core import shape_of

    shape = shape_of(value)
    return shape


@register(reshape)
def execute_reshape(context: Session, value: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    from ...ops.tensor_core import shape_of
    from ...runtime.weights import WeightRef

    source = shape_of(value)
    shape = tuple(shape)
    if any((type(d) is not int or d <= 0 for d in shape)) or prod(shape) != prod(source) or (not shape):
        raise ValueError(f"reshape must preserve element count: {source} -> {shape}")
    if isinstance(value, WeightRef):
        import torch

        with context.acquire(value, context.dtype or torch.float32) as tensor:
            return tensor.reshape(shape).clone()
    return value.reshape(shape)


@register(transpose)
def execute_transpose(context: Session, value: torch.Tensor, axes: Sequence[int]) -> torch.Tensor:
    from ...ops.tensor_core import shape_of

    shape = shape_of(value)
    axes = tuple(axes)
    if any((type(i) is not int for i in axes)) or sorted(axes) != list(range(len(shape))):
        raise ValueError(f"expected a permutation of {len(shape)} axes, got {axes}")
    return value.permute(axes)


@register(silu)
def execute_silu(context: Session, value: torch.Tensor) -> torch.Tensor:
    """Floating SiLU; the reference path does not emulate the device LUT."""
    from torch.nn.functional import silu as torch_silu

    return torch_silu(value)
