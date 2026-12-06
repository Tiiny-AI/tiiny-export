"""Matrix multiplication with static batch broadcasting; no implicit quantization policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..backends.mlir import matmul as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights import HMFP, QuantizationPolicy
from ..weights.sefp import SEFPWeightOperands
from ._validation import _precision


def _validate_double_quant(enabled: bool, precision: HMFP | QuantizationPolicy | None) -> None:
    if type(enabled) is not bool:
        raise TypeError("double_quant must be bool")
    if enabled and (not isinstance(precision, HMFP) or 16 not in (precision.activation_bits, precision.weight_bits)):
        raise ValueError("double_quant requires explicit HMFP with at least one 16-bit operand")


@operation(_mlir._double_quant_matmul)
def _double_quant_matmul(a: Tensor, b: Tensor, output: Any, precision: HMFP) -> Tensor:
    """XH2 frontend residual terms, with non-saturating sequential accumulation."""
    ...


@dataclass(frozen=True)
class MatMul:
    transpose_a: bool = False
    transpose_b: bool = False
    precision: HMFP | QuantizationPolicy | None = None
    double_quant: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        _precision(self.precision)
        _validate_double_quant(self.double_quant, self.precision)
        if type(self.transpose_a) is not bool or type(self.transpose_b) is not bool:
            raise TypeError("transpose flags must be bool")

    @operation(_mlir.lower_mat_mul)
    def __call__(self, a: Tensor, b: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class MatMulSEFP:
    """MatMul with a SEFP8 right-hand checkpoint weight."""

    transpose_a: bool = False

    def __post_init__(self) -> None:
        if type(self.transpose_a) is not bool:
            raise TypeError("transpose_a must be bool")

    @operation(_mlir.lower_mat_mul_sefp)
    def __call__(self, a: Tensor, weight: SEFPWeightOperands) -> Tensor: ...


def matmul_sefp(a: Tensor, weight: SEFPWeightOperands, *, transpose_a: bool = False) -> Tensor:
    return MatMulSEFP(transpose_a)(a, weight)


def matmul(
    a: Tensor,
    b: Tensor,
    *,
    precision: HMFP | QuantizationPolicy | None = None,
    double_quant: bool = False,
) -> Tensor:
    return MatMul(precision=precision, double_quant=double_quant)(a, b)


@dataclass(frozen=True)
class GroupMatMul:
    """Frontend GroupMatMul: group the left operand's third-last axis.

    groups=1 uses ordinary MatMul broadcasting. Otherwise A[-3] must equal
    groups * B[-3]; leading batch axes retain ordinary broadcast semantics.
    """

    groups: int
    precision: HMFP | QuantizationPolicy | None = None
    double_quant: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        from ._validation import _positive

        _positive(self.groups, "groups")
        _precision(self.precision)
        _validate_double_quant(self.double_quant, self.precision)

    @operation(_mlir.lower_group_mat_mul)
    def __call__(self, a: Tensor, b: Tensor) -> Tensor: ...


def group_matmul(
    a: Tensor,
    b: Tensor,
    groups: int,
    *,
    precision: HMFP | QuantizationPolicy | None = None,
    double_quant: bool = False,
) -> Tensor:
    return GroupMatMul(groups, precision, double_quant=double_quant)(a, b)
