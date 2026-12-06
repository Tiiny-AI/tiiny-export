"""Torch implementations for dynamic_slice operator declarations."""

from __future__ import annotations

import torch

from ...ops.dynamic_slice import DynamicSlice
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(DynamicSlice.__call__)
def execute_dynamic_slice(context: Session, self, x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:

    from ...runtime.weights import WeightRef

    if starts.dtype != torch.int32 or tuple(starts.shape) != (len(self.axes),):
        raise ValueError("DynamicSlice starts must be an INT32 vector with one entry per axis")

    def sliced(value: torch.Tensor) -> torch.Tensor:
        if starts.device != value.device:
            raise ValueError("DynamicSlice starts and input must be on the same device")
        if value.device.type == "cuda":
            for index, (axis, length, step) in enumerate(zip(self.axes, self.valid_length, self.steps, strict=True)):
                positions = starts[index].long() + torch.arange(length, device=value.device) * step
                context.check(
                    (positions >= 0) & (positions < value.shape[axis]), "DynamicSlice runtime window is out of bounds"
                )
                value = value.index_select(axis, positions.clamp(0, value.shape[axis] - 1))
            return value
        selection = [slice(None)] * value.ndim
        for axis, start, length, step in zip(self.axes, starts.tolist(), self.valid_length, self.steps, strict=True):
            if start < 0 or start + (length - 1) * step >= value.shape[axis]:
                raise ValueError("DynamicSlice runtime window is out of bounds")
            selection[axis] = slice(start, start + length * step, step)
        return value[tuple(selection)]

    if isinstance(x, WeightRef):
        with context.acquire(x, context.dtype or torch.float32) as value:
            return sliced(value).clone()
    return sliced(x)
