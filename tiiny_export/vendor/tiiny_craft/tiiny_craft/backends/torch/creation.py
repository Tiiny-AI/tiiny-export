"""Torch compositions of declared tensor operators."""

from __future__ import annotations

import torch

from ...ops.creation import Arange
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(Arange.__call__)
def execute_arange(
    context: Session, self, start: int | float, end: int | float | None = None, step: int | float = 1
) -> torch.Tensor:
    from ...ops.creation import arange

    return arange(start, end, step, dtype=self.dtype)
