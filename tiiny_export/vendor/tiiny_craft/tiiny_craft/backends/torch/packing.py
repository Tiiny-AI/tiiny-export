"""Packed storage preserves the floating reference arithmetic."""

import torch

from ...ops.packing import _pack_hmfp8
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_pack_hmfp8)
def execute_pack_hmfp8(context: Session, x: torch.Tensor, *, axis: int) -> torch.Tensor:
    if not x.is_floating_point():
        raise ValueError("HMFP8 packing requires floating reference activations")
    if axis >= x.ndim or x.shape[axis] % 64:
        raise ValueError("HMFP8 packing requires a valid axis with extent divisible by 64")
    return x
