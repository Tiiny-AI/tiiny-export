"""SSFP-default projection with explicit floating/HMFP probe policies."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import linear as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.policy import QuantizationPolicy
from ..weights.precision import HMFP
from ..weights.specs import LinearWeights, Weight
from ..weights.ssfp import SSFPLinearWeights
from ._validation import _positive, _precision
from .ssfp_linear import SSFPLinear


@dataclass(frozen=True)
class Linear:
    """Default SSFP4 weights and SEFP8 operands; explicit None selects floating weights."""

    in_features: int
    out_features: int
    precision: HMFP | QuantizationPolicy | None = field(default_factory=QuantizationPolicy)

    def __post_init__(self) -> None:
        _positive(self.in_features, "in_features")
        _positive(self.out_features, "out_features")
        if isinstance(self.precision, QuantizationPolicy):
            SSFPLinear(
                self.in_features,
                self.out_features,
                self.precision.weights.bits,
                activation_bits=self.precision.activations.bits,
            )
        else:
            _precision(self.precision)

    def apply(self, x: Tensor, parameters: LinearWeights | SSFPLinearWeights) -> Tensor:
        if isinstance(parameters, SSFPLinearWeights):
            return self(x, parameters)
        return self(x, parameters.weight, parameters.bias)

    @operation(_mlir.lower_linear)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | SSFPLinearWeights, bias: Tensor | Weight | None = None
    ) -> Tensor: ...
