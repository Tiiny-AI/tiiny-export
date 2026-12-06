"""Compiler layout constraints leave reference tensors untouched."""

import torch

from ...ops.layout import _preserve_layout
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_preserve_layout)
def execute_preserve_layout(context: Session, x: torch.Tensor, *, layout: str | None) -> torch.Tensor:
    return x
