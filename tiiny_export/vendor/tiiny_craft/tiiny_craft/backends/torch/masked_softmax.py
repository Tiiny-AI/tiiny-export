"""Torch implementations for masked_softmax operator declarations."""

from __future__ import annotations

import torch

from ...ops.masked_softmax import MaskedSoftmax, SinksMaskedSoftmax, masked_softmax
from ...ops.softmax import _native_softmax
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(masked_softmax)
def execute_masked_softmax(
    context: Session,
    x: torch.Tensor,
    past_kv_length: torch.Tensor | int,
    dim: int = -1,
    *,
    sinks: torch.Tensor | None = None,
    saturate: bool = False,
) -> torch.Tensor:
    """Causal softmax over the currently valid history."""

    if type(past_kv_length) is int:
        past_kv_length = torch.tensor([past_kv_length], dtype=torch.int32, device=x.device)
    return _native_softmax(x, dim, history=past_kv_length, sink=sinks, saturate=saturate)


@register(MaskedSoftmax.__call__)
def execute_masked_softmax_operator(
    context: Session, self, x: torch.Tensor, past_kv_length: torch.Tensor | int
) -> torch.Tensor:
    from ...ops.masked_softmax import masked_softmax

    return masked_softmax(x, past_kv_length, self.dim, saturate=self.saturate)


@register(SinksMaskedSoftmax.__call__)
def execute_sinks_masked_softmax(
    context: Session, self, x: torch.Tensor, past_kv_length: torch.Tensor | int, sinks: torch.Tensor | None = None
) -> torch.Tensor:
    from ...ops.masked_softmax import masked_softmax

    return masked_softmax(x, past_kv_length, self.dim, sinks=sinks, saturate=self.saturate)
