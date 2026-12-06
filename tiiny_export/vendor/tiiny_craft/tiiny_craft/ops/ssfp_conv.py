"""SSFP Conv2d using the same native packing operations as the XH2 frontend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import ssfp_conv as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.ssfp import SSFPConv2dWeights
from ._validation import _positive, _spatial


@dataclass(frozen=True)
class SSFPConv2d:
    """NCHW/NHWC FP16 input, prequantized group-64 SSFP weights.

    Activation operands default to SEFP8; activation_bits=16 explicitly selects SEFP16.
    Logical tail channels are packed by the native BFP conversion. Grouped
    convolution still requires Ci/groups divisible by 64 and Co by 32. The caller
    supplies finite positive scales and signed mantissas in the declared bit
    range. No checkpoint payloads are read and no alignment padding is added.
    Dilation and transposed convolution are outside this interface.
    SSFP8 currently has a compiled-device numerical mismatch; interpreter
    support does not establish production deployment correctness.
    """

    in_channels: int
    out_channels: int
    kernel_size: int | tuple[int, int]
    stride: int | tuple[int, int] = 1
    padding: int | tuple[int, int] = 0
    groups: int = 1
    bits: Literal[4, 5, 6, 7, 8] = 4
    layout: Literal["NCHW", "NHWC"] = "NCHW"
    relu: bool = False

    activation_bits: Literal[8, 16] = field(default=8, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.activation_bits) is not int or self.activation_bits not in (8, 16):
            raise ValueError("SSFP activation bits must be 8 or 16")
        for name in ("in_channels", "out_channels", "groups"):
            _positive(getattr(self, name), name)
        if self.in_channels % self.groups or self.out_channels % self.groups:
            raise ValueError("SSFP Conv channels must be divisible by groups")
        if self.groups > 1 and ((self.in_channels // self.groups) % 64 or self.out_channels % 32):
            raise ValueError("grouped SSFP Conv requires Ci/groups divisible by 64 and Co divisible by 32")
        if type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8):
            raise ValueError("SSFP Conv supports 4–8-bit weights")
        if self.layout not in ("NCHW", "NHWC"):
            raise ValueError("SSFP Conv layout must be NCHW or NHWC")
        if type(self.relu) is not bool:
            raise TypeError("relu must be bool")
        for name in ("kernel_size", "stride", "padding"):
            object.__setattr__(self, name, _spatial(getattr(self, name), 2, name, 0 if name == "padding" else 1))

    @operation(_mlir.lower_ssfp_conv2d)
    def __call__(self, x: Tensor, parameters: SSFPConv2dWeights) -> Tensor: ...
