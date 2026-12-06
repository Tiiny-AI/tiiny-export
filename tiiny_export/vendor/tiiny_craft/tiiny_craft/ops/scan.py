"""Native prefix reductions with explicit direction and saturation policy."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import scan as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.cumsum)
def cumsum(x: Tensor, dim: int, *, exclusive: bool = False, reverse: bool = False, saturate: bool = True) -> Tensor:
    """Prefix sum preserving dtype; integer overflow wraps as in the ONNX ABI."""
    ...


@dataclass(frozen=True)
class CumSum:
    dim: int
    exclusive: bool = False
    reverse: bool = False
    saturate: bool = True

    @operation(_mlir.lower_cum_sum)
    def __call__(self, x: Tensor) -> Tensor: ...
