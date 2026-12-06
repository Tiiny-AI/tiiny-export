"""Mathematical SnakeBeta reference with lazy coefficients on the Session device and dtype."""

from __future__ import annotations

from contextlib import ExitStack

import torch

from ...ops.binary import add, div, mul
from ...ops.snake_beta import _validate, snake_beta
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight


@register(snake_beta)
def execute_snake_beta(
    context: Session,
    x: torch.Tensor,
    alpha: torch.Tensor | WeightRef | Weight,
    beta: torch.Tensor | WeightRef | Weight,
    *,
    eps: float = 1e-9,
) -> torch.Tensor:
    if not x.is_floating_point():
        raise ValueError("SnakeBeta requires floating tensors")
    with ExitStack() as stack:
        parameters = []
        for value in (alpha, beta):
            if isinstance(value, (WeightRef, Weight)):
                dtype = value.binding.spec.dtype if isinstance(value, WeightRef) else value.dtype
                if not dtype.startswith("float"):
                    raise ValueError("SnakeBeta requires floating coefficients")
                value = stack.enter_context(context.acquire(value, x.dtype))
            if not isinstance(value, torch.Tensor) or value.dtype != x.dtype or value.device != x.device:
                raise ValueError("SnakeBeta coefficients must have the input dtype and device")
            parameters.append(value)
        alpha, beta = parameters
        _validate(tuple(x.shape), tuple(alpha.shape), tuple(beta.shape), eps)
        sine = torch.sin(mul(x, alpha))
        return add(x, div(mul(sine, sine), add(beta, eps)))
