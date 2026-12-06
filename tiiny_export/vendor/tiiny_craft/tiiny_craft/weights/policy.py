"""Project policy from SKILL R8 and xhquant XH2a defaults, separate from HMFP probes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import policy as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class WeightQuantization:
    bits: Literal[4, 5, 6, 7, 8] = 4
    fp_mode: Literal["ssfp"] = "ssfp"
    hidden_bit: bool = False
    nshare: int = 64

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8):
            raise ValueError("project weight policy supports 4 through 8 bits")
        if self.fp_mode != "ssfp" or self.hidden_bit is not False or self.nshare != 64:
            raise ValueError("project weight policy requires SSFP, no hidden bit and nshare=64")


@dataclass(frozen=True)
class ActivationQuantization:
    """Required Linear/Conv operand conversion; graph activations remain FP16 by default."""

    bits: Literal[8, 16] = 8
    fp_mode: Literal["sefp"] = "sefp"
    hidden_bit: bool = True
    nshare: int = 64

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in (8, 16) or self.fp_mode != "sefp":
            raise ValueError("Linear/Conv input operands require 8/16-bit SEFP")
        if self.hidden_bit is not True or self.nshare != 64:
            raise ValueError("Linear/Conv input quantization requires hidden_bit=True and nshare=64")

    @operation(_mlir.lower_activation)
    def pack(self, value: Tensor, *, axis: int = -1) -> Tensor: ...


@dataclass(frozen=True)
class LayerNormPolicy:
    keep_fp32_mean: bool = True
    force_fp32: bool = True

    def __post_init__(self) -> None:
        if self.keep_fp32_mean is not True or self.force_fp32 is not True:
            raise ValueError("project LayerNorm policy requires FP32 statistics")


@dataclass(frozen=True)
class QuantizationPolicy:
    """FP16 logical activations with SEFP8 inputs by default and SSFP4–8 weights for Linear/Conv."""

    weights: WeightQuantization = field(default_factory=WeightQuantization)
    activations: ActivationQuantization = field(default_factory=ActivationQuantization)
    layer_norm: LayerNormPolicy = field(default_factory=LayerNormPolicy)
    activation_dtype: Literal["float16"] = "float16"

    def __post_init__(self) -> None:
        if self.activation_dtype != "float16":
            raise ValueError("default logical activations must be float16")

    def require_lowering(self) -> None:
        raise NotImplementedError(
            "this operator has not integrated the required SSFP mapping: "
            "FP16 logical activations -> SEFP8/16 input operands, SSFP4–8 weights. "
            "This hardware policy must not be replaced by the HMFP probe path."
        )
