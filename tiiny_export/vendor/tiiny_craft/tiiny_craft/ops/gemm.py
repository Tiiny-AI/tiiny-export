"""Rank-two GEMM with explicit scaling and unidirectional bias broadcasting."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..backends.mlir import gemm as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights import HMFP, QuantizationPolicy
from .matmul import MatMul


@dataclass(frozen=True)
class Gemm:
    alpha: float = 1.0
    beta: float = 1.0
    trans_a: bool = False
    trans_b: bool = False
    precision: HMFP | QuantizationPolicy | None = None

    def __post_init__(self) -> None:
        for name, value in (("alpha", self.alpha), ("beta", self.beta)):
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 65504:
                raise ValueError(f"Gemm {name} must be a finite FP16-range scalar")
        MatMul(self.trans_a, self.trans_b, self.precision)

    @operation(_mlir.lower_gemm)
    def __call__(self, a: Tensor, b: Tensor, c: Tensor | None = None) -> Tensor: ...


def gemm(
    a: Tensor,
    b: Tensor,
    c: Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    trans_a: bool = False,
    trans_b: bool = False,
    precision: HMFP | QuantizationPolicy | None = None,
) -> Tensor:
    return Gemm(alpha, beta, trans_a, trans_b, precision)(a, b, c)
