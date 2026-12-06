"""FP16 SnakeBeta lowered to VP range reduction and an explicit native sin-squared LUT."""

from __future__ import annotations

from functools import lru_cache
from math import pi

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ops.activation import round
from ...ops.binary import add, div, mul, sub
from ...ops.lut import LUT
from ...weights.specs import Weight, resolve_weight
from .constant import constant
from .tensor_core import f16_shape


@lru_cache(maxsize=1)
def _sin_squared_table() -> np.ndarray:
    cuts = np.concatenate(([-0.50390625], np.linspace(-0.5, 0.5, 9), [0.50390625])).astype(np.float16)
    points = np.concatenate(
        ([cuts[0]], *[np.linspace(a, b, 32, endpoint=False) for a, b in zip(cuts[1:-2], cuts[2:-1])], cuts[-2:])
    )
    values = (np.sin(points.astype(np.float64) * pi) ** 2).astype(np.float16)
    scales = (np.array([1] + [32] * 8 + [1], np.float32) / np.diff(cuts.astype(np.float32))).astype(np.float16)
    # Native LUT ABI: f1..f258, f0, ten scales, eleven cut points.
    table = np.concatenate((values[1:], values[:1], scales, cuts)).astype(np.float16)
    table.setflags(write=False)
    return table


def snake_beta(x: ir.Value, alpha: ir.Value | Weight, beta: ir.Value | Weight, *, eps: float = 1e-9) -> ir.Value:
    from ...ops.snake_beta import _validate

    alpha, beta = resolve_weight(alpha), resolve_weight(beta)
    _validate(f16_shape(x), f16_shape(alpha), f16_shape(beta), eps)
    theta = mul(x, alpha)
    u = mul(theta, 1 / pi)
    # Keep native Round: a float->integer->float Cast pair can be folded away by HMCC.
    fraction = sub(u, round(u))
    xh2.register_dialect(ir.Context.current)
    squared = LUT()(fraction, constant(_sin_squared_table()))
    return add(x, div(squared, add(beta, eps)))
