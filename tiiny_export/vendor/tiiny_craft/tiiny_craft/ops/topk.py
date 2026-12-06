"""Native TopK with explicit algorithm and values/indices outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import topk as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class TopK:
    k: int
    dim: int = -1
    largest: bool = True
    sorted: bool = True
    algorithm: Literal["stable", "xh2_vp"] = field(default="stable", kw_only=True)

    def __post_init__(self) -> None:
        if self.algorithm not in ("stable", "xh2_vp"):
            raise ValueError("TopK algorithm must be stable or xh2_vp")
        if type(self.k) is not int or self.k <= 0:
            raise ValueError("TopK k must be a positive integer")
        if type(self.largest) is not bool or type(self.sorted) is not bool:
            raise TypeError("TopK largest/sorted must be bool")

    @operation(_mlir.lower_top_k)
    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]: ...


def topk(
    x: Tensor,
    k: int,
    dim: int = -1,
    *,
    largest: bool = True,
    sorted: bool = True,
    algorithm: Literal["stable", "xh2_vp"] = "stable",
) -> tuple[Tensor, Tensor]:
    return TopK(k, dim, largest, sorted, algorithm=algorithm)(x)
