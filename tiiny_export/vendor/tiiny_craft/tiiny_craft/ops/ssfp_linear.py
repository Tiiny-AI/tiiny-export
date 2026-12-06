"""SSFP checkpoint projection using native compiler weight transforms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import ssfp_linear as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.ssfp import SSFPLinearWeights


@dataclass(frozen=True)
class SSFPLinear:
    """Project FP16 input with pre-quantized SSFP4–8 mantissa + scale.

    Matches the compiler's quantized PipelinedTe operand path. Requires
    producer-aligned Ci%64=0. When output channels are not divisible by 32,
    ``nn.Linear`` and ``SSFPQuantizer(..., "linear")`` zero-pad quantized
    operands offline to ``ceil(Co/32)*32`` so SSFP4–8 lower
    through PipelinedTe followed by a trailing slice back to ``Co``.
    Direct callers passing unpadded Co%32!=0 operands support SSFP4–7.
    Accepts [..., Ci], flattening leading axes for the native rank-three ABI.
    Does not quantize a floating checkpoint. The general Linear policy delegates
    here. By default, activation packing matches the source SEFP8 CPU reference;
    the interpreter uses FP32 accumulation and differs from the source CPU TE
    arithmetic model. Device equivalence remains unverified.
    """

    in_features: int
    out_features: int
    bits: Literal[4, 5, 6, 7, 8] = 4

    activation_bits: Literal[8, 16] = field(default=8, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.activation_bits) is not int or self.activation_bits not in (8, 16):
            raise ValueError("SSFP activation bits must be 8 or 16")
        if type(self.in_features) is not int or self.in_features <= 0 or self.in_features % 64:
            raise ValueError("SSFPLinear in_features must be a positive multiple of 64")
        if type(self.out_features) is not int or self.out_features <= 0:
            raise ValueError("SSFPLinear out_features must be a positive integer")
        if type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8):
            raise ValueError("SSFPLinear bits must be an integer from 4 through 8")

    @operation(_mlir.lower_ssfp_linear)
    def __call__(self, x: Tensor, parameters: SSFPLinearWeights) -> Tensor: ...
