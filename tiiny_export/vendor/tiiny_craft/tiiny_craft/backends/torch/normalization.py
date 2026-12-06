"""Reference normalization with a fixed floating accumulation policy."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from ...ops.normalization import GroupNorm, LayerNorm, Normalization, RMSNorm
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef


@register(Normalization.__call__)
def execute_normalization(context: Session, operator: Normalization, x: torch.Tensor) -> torch.Tensor:
    if not -x.ndim <= operator.dim < x.ndim:
        raise ValueError("Normalization axis is out of range")
    return F.normalize(x.float(), p=operator.p, dim=operator.dim, eps=operator.eps).to(x.dtype)


@register(RMSNorm.__call__)
def execute_rmsnorm(
    context: Session, operator: RMSNorm, x: torch.Tensor, weight: WeightRef | torch.Tensor
) -> torch.Tensor:
    if x.shape[-1] != operator.hidden_size:
        raise ValueError("RMSNorm input must end in hidden_size")
    with context.acquire(weight, torch.float32) as scale:
        if tuple(scale.shape) != (operator.hidden_size,):
            raise ValueError("RMSNorm scale must match hidden_size")
        value = x.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + operator.eps)
        return (normalized * scale).to(x.dtype)


@register(LayerNorm.__call__)
@register(GroupNorm.__call__)
def execute_norm(
    context: Session,
    operator: LayerNorm | GroupNorm,
    x: torch.Tensor,
    weight: WeightRef | torch.Tensor | None = None,
    bias: WeightRef | torch.Tensor | None = None,
) -> torch.Tensor:
    with ExitStack() as stack:
        scale = stack.enter_context(context.acquire(weight, torch.float32)) if weight is not None else None
        offset = stack.enter_context(context.acquire(bias, torch.float32)) if bias is not None else None
        if isinstance(operator, LayerNorm):
            result = F.layer_norm(x.float(), operator.normalized_shape, scale, offset, operator.eps)
        else:
            result = F.group_norm(x.float(), operator.num_groups, scale, offset, operator.eps)
    return result.to(x.dtype)
