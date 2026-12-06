"""Feature-map resize with explicit output size and HMCC frontend coordinate conventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from ..backends.mlir import resize as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._validation import _spatial


@dataclass(frozen=True)
class Resize2d:
    """Static FP16 resize; unsupported interpolation modes fail explicitly."""

    size: int | tuple[int, int]
    mode: str = "nearest"
    align_corners: bool = False
    layout: str = "NCHW"
    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        object.__setattr__(self, "size", _spatial(self.size, 2, "size"))
        if self.mode in ("bicubic", "nearest-exact"):
            raise NotImplementedError(f"{self.mode} Resize has no supported XH2 frontend/lowering contract")
        if self.mode not in ("nearest", "bilinear"):
            raise ValueError("Resize2d supports nearest or bilinear")
        if type(self.align_corners) is not bool or (self.mode not in ("bilinear", "bicubic") and self.align_corners):
            raise ValueError("align_corners requires bilinear/bicubic mode and a boolean value")
        if self.layout not in ("NCHW", "NHWC"):
            raise ValueError("Resize2d layout must be NCHW or NHWC")

    @operation(_mlir.lower_resize2d)
    def __call__(self, x: Tensor) -> Tensor: ...

    @operation(_mlir.lower_resize2d_apply)
    def _apply(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Resize:
    """Feature resize following xhquant's NCHW / rank-three speech convention."""

    size: int | tuple[int, int] | None = None
    scale_factor: float | tuple[float, float] | None = None
    resize_mode: str = "nearest"
    align_corners: bool | None = None
    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if (self.size is None) == (self.scale_factor is None):
            raise ValueError("Resize requires exactly one of size or scale_factor")
        if self.size is not None:
            object.__setattr__(self, "size", _spatial(self.size, 2, "size"))
        if self.scale_factor is not None:
            values = (self.scale_factor,) * 2 if type(self.scale_factor) in (int, float) else tuple(self.scale_factor)
            if len(values) != 2 or any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in values):
                raise ValueError("Resize scale_factor must contain two finite positive values")
            object.__setattr__(self, "scale_factor", tuple(float(v) for v in values))
        if self.resize_mode in ("nearest-exact", "bicubic", "linear", "area"):
            raise NotImplementedError(f"{self.resize_mode} Resize has no supported XH2 frontend/lowering contract")
        if self.resize_mode not in ("nearest", "bilinear"):
            raise ValueError("Resize supports nearest or bilinear")
        if self.align_corners is not None and type(self.align_corners) is not bool:
            raise TypeError("align_corners must be bool or None")
        if self.align_corners and self.resize_mode in ("nearest", "nearest-exact", "area"):
            raise ValueError("align_corners requires a linear interpolation mode")

    @operation(_mlir.lower_resize)
    def __call__(self, x: Tensor) -> Tensor: ...
