"""Torch implementations for rope operator declarations."""

from __future__ import annotations

import torch

from ...ir.tensor import f16_shape
from ...ops.rope import RoPE
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(RoPE.__call__)
def execute_ro_pe(context: Session, self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    shape, cosine, sine = (f16_shape(value) for value in (x, cos, sin))
    if len(shape) < 2 or len(cosine) != len(shape) or len(sine) != len(shape):
        raise ValueError("RoPE requires equal ranks >= 2 for input, cos and sin")
    if shape[-1] % 2 or cosine[-1] != shape[-1] or sine != cosine:
        raise ValueError("RoPE requires equal cos/sin shapes and the full even input head width")
    if any((c not in (1, size) for size, c in zip(shape[:-1], cosine[:-1], strict=True))):
        raise ValueError("RoPE cos/sin leading dimensions must broadcast to input")

    first, second = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-second, first), dim=-1) * sin.to(x.dtype)
