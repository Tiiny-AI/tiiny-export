"""Mamba1 selective scan with native fused per-chunk recurrence/readout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from ..backends.mlir import mamba1 as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight


@operation(_mlir._vp)
def _vp(lhs: Tensor, rhs: Tensor, kind: Any) -> Tensor: ...


@dataclass(frozen=True)
class Mamba1SelectiveScan:
    """FP16 x/dt:[B,T,D], A:[D,N], B/C:[B,T,N], D:[D], state:[B,D,N].

    Returns (output, final_state), without input mutation. Caller guarantees
    finite dt>=0 and finite A<=0; projection, softplus(dt) and output gating
    are external. Runtime values are not checked in the graph.
    """

    chunk_size: int = 32
    direction: Literal["forward", "reverse"] = "forward"
    state_is_cache: ClassVar[bool] = False
    returns_state: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or not 1 <= self.chunk_size <= 64:
            raise ValueError("chunk_size must be an integer in [1,64]")
        if self.direction not in ("forward", "reverse"):
            raise ValueError("Mamba1 direction must be forward or reverse")

    @operation(_mlir.lower_mamba1_selective_scan)
    def __call__(
        self,
        x: Tensor,
        dt: Tensor,
        A: Tensor | Weight,
        B: Tensor,
        C: Tensor,
        D: Tensor | Weight,
        initial_state: Tensor,
    ) -> tuple[Tensor, Tensor]: ...
