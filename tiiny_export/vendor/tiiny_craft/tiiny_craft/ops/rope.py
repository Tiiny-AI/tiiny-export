"""Full-width half-rotation RoPE with caller-provided positional embeddings."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import rope as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class RoPE:
    """Apply x*cos + concat(-x_second_half, x_first_half)*sin on the last axis.

    FP16 inputs, rank >= 2, full even head width. Cos/sin have the same rank as
    x and broadcast only over leading dimensions. No position generation,
    interleaved layout conversion or partial rotary expansion is performed.
    """

    @operation(_mlir.lower_ro_pe)
    def __call__(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor: ...
