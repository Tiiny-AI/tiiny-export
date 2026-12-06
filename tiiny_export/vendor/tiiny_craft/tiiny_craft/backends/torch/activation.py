"""Floating unary operations used by the image transformer."""

import torch
from torch.nn import functional as F

from ...ops.activation import _unary, clip, lut_activation, softmax_exp
from ...ops.tensor_core import shape_of
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(softmax_exp)
def execute_softmax_exp(context: Session, x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x.float()).to(x.dtype)


@register(lut_activation)
def execute_lut_activation(context: Session, x: torch.Tensor, table, *, kind: str) -> torch.Tensor:
    if kind not in ("silu", "sigmoid", "softplus", "exp"):
        raise ValueError(f"unsupported LUT activation: {kind}")
    if shape_of(table) != (280,):
        raise ValueError("cached-v2 activation tables require 280 FP16 elements")
    if kind == "silu":
        return F.silu(x)
    return execute_unary(context, x, kind)


@register(_unary)
def execute_unary(
    context: Session,
    x: torch.Tensor,
    kind: str,
    *,
    alpha: float | None = None,
    gamma: float | None = None,
    approximate: bool | None = None,
) -> torch.Tensor:
    if kind == "abs":
        return torch.abs(x)
    if kind == "tanh":
        return torch.tanh(x)
    if kind == "relu":
        return F.relu(x)
    if kind == "sigmoid":
        return torch.sigmoid(x)
    if kind == "gelu":
        return F.gelu(x, approximate="tanh" if approximate else "none")
    if kind == "exp":
        return torch.exp(x.float()).to(x.dtype)
    if kind == "log":
        return torch.log(x.float()).to(x.dtype)
    if kind == "hardsigmoid":
        return F.hardsigmoid(x.float()).to(x.dtype)
    if kind == "hardswish":
        return F.hardswish(x.float()).to(x.dtype)
    if kind == "softplus":
        return F.softplus(x.float()).to(x.dtype)
    if kind == "reciprocal":
        result = torch.reciprocal(x)
        return result.clamp(-65504, 65504) if x.dtype == torch.float16 else result
    if kind == "sqrt":
        return torch.sqrt(x.float()).to(x.dtype)
    if kind == "rsqrt":
        result = torch.rsqrt(x.float()).to(x.dtype)
        return result.clamp(-65504, 65504) if x.dtype == torch.float16 else result
    raise NotImplementedError(f"Torch reference unary operation {kind!r} is not implemented")


@register(clip)
def execute_clip(
    context: Session,
    x: torch.Tensor,
    minimum: float | torch.Tensor | None = None,
    maximum: float | torch.Tensor | None = None,
) -> torch.Tensor:
    if minimum is not None:
        x = torch.maximum(x, torch.as_tensor(minimum, dtype=x.dtype, device=x.device))
    if maximum is not None:
        x = torch.minimum(x, torch.as_tensor(maximum, dtype=x.dtype, device=x.device))
    return x
