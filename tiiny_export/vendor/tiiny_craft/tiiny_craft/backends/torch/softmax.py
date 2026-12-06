"""Torch implementations for softmax operator declarations."""

from __future__ import annotations

import torch

from ...ir.tensor import f16_shape
from ...ops.softmax import LogSoftmax, Softmax, _native_softmax
from ...ops.tensor import _axis
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_native_softmax)
def execute_native_softmax(
    context: Session,
    x: torch.Tensor,
    dim: int,
    *,
    history: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    saturate: bool = False,
) -> torch.Tensor:
    if type(saturate) is not bool:
        raise TypeError("saturate must be bool")
    shape = f16_shape(x)
    axis = _axis(dim, len(shape))

    value = x.float()
    if history is not None:
        if axis != len(shape) - 1 or len(shape) < 2:
            raise ValueError("causal softmax requires the final axis and rank >= 2")
        past = history.reshape(()).long()
        context.check((past >= 0) & (past + shape[-2] <= shape[-1]), "softmax history exceeds key capacity")
        rows = past + torch.arange(shape[-2], device=x.device)[:, None]
        columns = torch.arange(shape[-1], device=x.device)[None, :]
        value = value.masked_fill(columns > rows, float("-inf"))
    if sink is not None:
        expanded = sink.float().expand((*shape[:axis], 1, *shape[axis + 1 :]))
        value = torch.cat((value, expanded), dim=axis)
    result = torch.softmax(value, dim=axis)
    if sink is not None:
        result = result.narrow(axis, 0, shape[axis])
    return result.to(x.dtype) if sink is not None or history is not None else result


@register(Softmax.__call__)
def execute_softmax(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    from ...ops.softmax import _native_softmax

    return _native_softmax(x, self.dim, saturate=self.saturate)


@register(LogSoftmax.__call__)
def execute_log_softmax(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.log_softmax(x.float(), dim=self.dim).to(x.dtype)
