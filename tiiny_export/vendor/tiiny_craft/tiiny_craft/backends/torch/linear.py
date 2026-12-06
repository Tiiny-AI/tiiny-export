"""Floating projections over explicitly bound logical parameters."""

import torch
from torch.nn import functional as F

from ...ops.linear import Linear
from ...ops.ssfp_linear import SSFPLinear
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.ssfp import SSFPLinearWeights


@register(Linear.__call__)
def execute_linear(
    context: Session,
    operator: Linear,
    x: torch.Tensor,
    weight: WeightRef | torch.Tensor | SSFPLinearWeights,
    bias: WeightRef | torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(weight, SSFPLinearWeights):
        if bias is not None:
            raise ValueError("structured Linear weights already contain the bias")
        weight, bias = weight.mantissa, weight.bias
    if x.shape[-1] != operator.in_features:
        raise ValueError("Linear input must end in in_features")
    with context.acquire(weight, x.dtype, logical=True) as tensor:
        if tuple(tensor.shape) != (operator.out_features, operator.in_features):
            raise ValueError("Linear logical weight must have shape [out_features,in_features]")
        if bias is None:
            return F.linear(x, tensor)
        with context.acquire(bias, x.dtype) as offset:
            return F.linear(x, tensor, offset)


@register(SSFPLinear.__call__)
def execute_ssfp_linear(
    context: Session, operator: SSFPLinear, x: torch.Tensor, parameters: SSFPLinearWeights
) -> torch.Tensor:
    reference = parameters.mantissa
    if isinstance(reference, WeightRef) and reference.binding.recipe is not None:
        if len(reference.binding.recipe.source_spec.shape) == 2:
            return execute_linear(context, operator, x, parameters)
    if x.shape[-1] != operator.in_features:
        raise ValueError("SSFPLinear input must end in in_features")
    with (
        context.acquire(reference, torch.float32) as mantissa,
        context.acquire(parameters.scale, torch.float32) as scale,
    ):
        aligned_out = (operator.out_features + 31) // 32 * 32
        valid_co = (operator.out_features, aligned_out)
        if (
            mantissa.ndim != 3
            or mantissa.shape[:2] != (operator.in_features // 64, 64)
            or mantissa.shape[2] not in valid_co
        ):
            raise ValueError("SSFPLinear mantissa must be [Ci/64,64,Co] or 32-aligned Co")
        if tuple(scale.shape) != (operator.in_features // 64, 1, mantissa.shape[2]):
            raise ValueError("SSFPLinear scale must match mantissa [Ci/64,1,Co]")
        if mantissa.shape[2] != operator.out_features:
            mantissa = mantissa[..., : operator.out_features]
            scale = scale[..., : operator.out_features]
        weight = (mantissa * scale).reshape(operator.in_features, operator.out_features).to(x.dtype)
        result = x @ weight
    if parameters.bias is not None:
        with context.acquire(parameters.bias, x.dtype) as bias:
            result = result + bias
    return result
