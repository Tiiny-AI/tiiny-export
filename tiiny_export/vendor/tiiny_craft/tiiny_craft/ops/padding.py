"""Model-semantic static padding, not an implicit hardware-alignment pass."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from ..backends.mlir import padding as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class Pad:
    """PyTorch-order pairs: (last_low, last_high, second_last_low, ...).

    Native constant/reflect/edge modes require nonnegative pads. Circular padding
    uses the frontend Slice/Concat expansion with the same restriction.
    ONNX wrap has no native Pad mode here and is explicitly rejected.
    """

    pads: tuple[int, ...]
    mode: Literal["constant", "reflect", "edge", "replicate", "wrap", "circular"] = "constant"
    value: int | float = 0

    def __post_init__(self) -> None:
        if not isinstance(self.pads, tuple) or len(self.pads) % 2 or any(type(p) is not int for p in self.pads):
            raise ValueError("pads must be an even-length tuple of integers")
        if self.mode not in ("constant", "reflect", "edge", "replicate", "wrap", "circular"):
            raise ValueError("Pad supports constant, reflect, edge/replicate, wrap and circular modes")
        if type(self.value) not in (int, float) or not isfinite(self.value):
            raise ValueError("padding value must be a finite int/float")
        if self.mode != "constant" and self.value != 0:
            raise ValueError("nonconstant padding does not accept a nonzero value")
        if self.mode == "wrap":
            raise NotImplementedError("wrap padding has no native XH2 Pad mode")
        if any(value < 0 for value in self.pads):
            if self.mode == "circular":
                raise NotImplementedError("negative circular padding has no validated frontend slicing contract")
            raise NotImplementedError("negative padding is rejected by native Pad; use an explicit Slice for cropping")

    @operation(_mlir.lower_pad)
    def __call__(self, x: Tensor) -> Tensor: ...


def pad(
    x: Tensor,
    pads: tuple[int, ...],
    mode: Literal["constant", "reflect", "edge", "replicate", "wrap", "circular"] = "constant",
    value: int | float = 0,
) -> Tensor:
    return Pad(pads, mode, value)(x)
