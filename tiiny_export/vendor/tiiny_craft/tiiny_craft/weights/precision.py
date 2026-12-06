"""Explicit HMFP compute formats; logical FP16 does not imply FP16 TE arithmetic."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import precision as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class HMFP:
    activation_bits: int = 16
    weight_bits: int = 8

    def __post_init__(self) -> None:
        for bits in (self.activation_bits, self.weight_bits):
            if type(bits) is not int or bits not in (8, 16):
                raise ValueError("HMFP supports 8/16-bit operands; INT4 checkpoint packing is a separate contract")

    @operation(_mlir.lower_hmfp)
    def pack(self, value: Tensor, *, weight: bool, axis: int) -> Tensor: ...
