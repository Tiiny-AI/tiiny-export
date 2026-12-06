"""Floating Conv2d over logical checkpoint parameters."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from ...ops.conv import _Conv
from ...ops.ssfp_conv import SSFPConv2d
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.ssfp import SSFPConv2dWeights


@register(_Conv.__call__)
@register(SSFPConv2d.__call__)
def execute_conv2d(
    context: Session,
    operator: _Conv | SSFPConv2d,
    x: torch.Tensor,
    weight: WeightRef | torch.Tensor | SSFPConv2dWeights,
    bias: WeightRef | torch.Tensor | None = None,
) -> torch.Tensor:
    if len(operator.kernel_size) != 2 or getattr(operator, "transposed", False):
        raise NotImplementedError("Torch reference convolution currently supports ordinary Conv2d")
    if isinstance(weight, SSFPConv2dWeights):
        if bias is not None:
            raise ValueError("structured convolution parameters already contain the bias")
        weight, bias = weight.mantissa, weight.bias
    value = x.permute(0, 3, 1, 2) if operator.layout == "NHWC" else x
    with ExitStack() as stack:
        kernel = stack.enter_context(context.acquire(weight, x.dtype, logical=True))
        offset = stack.enter_context(context.acquire(bias, x.dtype)) if bias is not None else None
        result = F.conv2d(
            value, kernel, offset, operator.stride, operator.padding, getattr(operator, "dilation", 1), operator.groups
        )
    if getattr(operator, "with_relu", False) or getattr(operator, "relu", False):
        result = F.relu(result)
    return result.permute(0, 2, 3, 1) if operator.layout == "NHWC" else result
