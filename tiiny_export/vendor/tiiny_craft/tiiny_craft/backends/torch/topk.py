"""TopK reference kernels, including deterministic source-order ties for stable selection."""

import torch

from ...ops.topk import TopK
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(TopK.__call__)
def execute_top_k(context: Session, operator: TopK, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32):
        raise TypeError("TopK supports floating tensors and signed INT16/32")
    if not -x.ndim <= operator.dim < x.ndim:
        raise ValueError("TopK dim is out of range")
    if operator.k > x.shape[operator.dim]:
        raise ValueError("TopK k exceeds selected axis")
    if operator.algorithm == "stable":
        indices = torch.argsort(x, dim=operator.dim, descending=operator.largest, stable=True)
        indices = indices.narrow(operator.dim, 0, operator.k)
        values = torch.gather(x, operator.dim, indices)
    else:
        values, indices = torch.topk(x, operator.k, dim=operator.dim, largest=operator.largest, sorted=operator.sorted)
    return values, indices.to(torch.int32)
