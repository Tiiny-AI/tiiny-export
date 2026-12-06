"""Torch compositions of declared tensor operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...ir.tensor import reshape, transpose
from ...ops.rearrange import DepthToSpace, Reshape, SpaceToDepth, Transpose
from ...ops.shape import Repeat, Stack, repeat, stack
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(repeat)
def execute_repeat(context: Session, x: torch.Tensor, repeats: Sequence[int]) -> torch.Tensor:
    repeats = tuple(repeats)
    if len(repeats) < x.ndim or any(type(count) is not int or count <= 0 for count in repeats):
        raise ValueError("repeat requires positive integer repeats and at least input rank entries")
    return x.repeat(repeats)


@register(Repeat.__call__)
def execute_repeat_module(context: Session, operator: Repeat, x: torch.Tensor) -> torch.Tensor:
    return repeat(x, operator.repeats)


@register(Reshape.__call__)
def execute_reshape(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    return reshape(x, self.shape)


@register(Transpose.__call__)
def execute_transpose(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    return transpose(x, self.axes)


@register(stack)
def execute_stack(context: Session, values: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    if not values:
        raise ValueError("stack requires at least one tensor")
    if any(value.device != values[0].device or value.dtype != values[0].dtype for value in values):
        raise ValueError("stack requires matching device and dtype")
    return torch.stack(tuple(values), dim=dim)


@register(Stack.__call__)
def execute_stack_module(context: Session, self, values: Sequence[torch.Tensor]) -> torch.Tensor:
    return stack(values, self.dim)


@register(DepthToSpace.__call__)
def execute_depth_to_space(context: Session, operator: DepthToSpace, x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("DepthToSpace requires NCHW rank-4 input")
    n, channels, height, width = x.shape
    block = operator.blocksize
    if channels % (block * block):
        raise ValueError("channels must be divisible by blocksize squared")
    channels //= block * block
    if operator.mode == "DCR":
        value = x.reshape(n, block, block, channels, height, width).permute(0, 3, 4, 1, 5, 2)
    else:
        value = x.reshape(n, channels, block, block, height, width).permute(0, 1, 4, 2, 5, 3)
    return value.reshape(n, channels, height * block, width * block)


@register(SpaceToDepth.__call__)
def execute_space_to_depth(context: Session, operator: SpaceToDepth, x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("SpaceToDepth requires NCHW rank-4 input")
    n, channels, height, width = x.shape
    block = operator.blocksize
    if height % block or width % block:
        raise ValueError("spatial dimensions must be divisible by blocksize")
    value = x.reshape(n, channels, height // block, block, width // block, block)
    axes = (0, 3, 5, 1, 2, 4) if operator.mode == "DCR" else (0, 1, 3, 5, 2, 4)
    return value.permute(axes).reshape(n, channels * block * block, height // block, width // block)
