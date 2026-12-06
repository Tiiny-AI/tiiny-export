"""Static scaled dot-product attention, preserving the native XH2 attention op."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..backends.mlir import attention as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class ScaledDotProductAttention:
    """FP16 Q/K/V, MHA/GQA/MQA, additive broadcast mask; no cache mutation or dropout."""

    scale: float | None = None
    layout: str = "BHSD"

    def __post_init__(self) -> None:
        if self.layout not in ("BHSD", "BSHD"):
            raise ValueError("attention layout must be BHSD or BSHD")
        if self.scale is not None and (
            isinstance(self.scale, bool) or not isfinite(self.scale) or abs(self.scale) > 65504
        ):
            raise ValueError("scale must be finite and representable in FP16")

    @operation(_mlir.lower_scaled_dot_product_attention)
    def __call__(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor: ...
