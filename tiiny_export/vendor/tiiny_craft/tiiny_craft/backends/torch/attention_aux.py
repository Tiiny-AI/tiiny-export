"""Torch implementations for attention_aux operator declarations."""

from __future__ import annotations

import torch

from ...ops.attention_aux import MaskedAdd, SinksSoftmax, masked_add
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(masked_add)
def execute_masked_add(context: Session, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    "QMaskedAdd export: two XH2 FP16 additions with frontend saturation."
    from ...ops.binary import add

    return add(add(x, mask), mask)


@register(MaskedAdd.__call__)
def execute_masked_add_operator(context: Session, self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    from ...ops.attention_aux import masked_add

    return masked_add(x, mask)


@register(SinksSoftmax.__call__)
def execute_sinks_softmax(context: Session, self, x: torch.Tensor, sinks: torch.Tensor | None = None) -> torch.Tensor:
    from ...ops.attention_aux import sinks_softmax

    return sinks_softmax(x, self.dim, sinks, saturate=self.saturate)
