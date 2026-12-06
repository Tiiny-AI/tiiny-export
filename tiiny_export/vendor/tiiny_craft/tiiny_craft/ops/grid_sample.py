"""NCHW grid sampling through the native channel-last XH2 operation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import grid_sample as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class GridSample:
    """FP16 2D input/grid, normalized (x,y) coordinates, FP16 output.

    Finite coordinates are expected. Nonfinite grid-coordinate behavior is not
    guaranteed to match PyTorch. No implicit batch broadcast or dtype conversion.
    """

    mode: Literal["bilinear", "nearest"] = "bilinear"
    padding_mode: Literal["zeros", "border", "reflection"] = "zeros"
    align_corners: bool | None = False
    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if self.mode not in ("bilinear", "nearest"):
            raise ValueError("GridSample supports bilinear or nearest; bicubic is not implemented")
        if self.mode == "nearest":
            raise NotImplementedError("native GridSample kernel does not support nearest interpolation")
        if self.padding_mode not in ("zeros", "border", "reflection"):
            raise ValueError("GridSample padding_mode must be zeros, border or reflection")
        if self.padding_mode == "reflection":
            raise NotImplementedError("native GridSample kernel does not support reflection padding")
        if self.align_corners is not None and type(self.align_corners) is not bool:
            raise TypeError("align_corners must be bool or None")

    @operation(_mlir.lower_grid_sample)
    def __call__(self, input: Tensor, grid: Tensor) -> Tensor: ...


def grid_sample(
    input: Tensor,
    grid: Tensor,
    *,
    mode: Literal["bilinear", "nearest"] = "bilinear",
    padding_mode: Literal["zeros", "border", "reflection"] = "zeros",
    align_corners: bool | None = False,
    saturate: bool = False,
) -> Tensor:
    return GridSample(mode, padding_mode, align_corners, saturate=saturate)(input, grid)
