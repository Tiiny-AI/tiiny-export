"""Dynamic crop/resize with static output storage and explicit YUV planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..backends.mlir import dynamic_image_resize as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._validation import _spatial
from .image_resize import _integers


@dataclass(frozen=True)
class DynamicImageResize:
    """Call (x, crop_info, uv=None); size is final output H/W, including padding.

    Native bilinear YUV resizing uses signed INT32 crop_info [10], [1,10] or [2,10]:
    top,left,crop_h,crop_w,dst_h,dst_w,pad_top,pad_left,pad_bottom,pad_right.
    Static pad_size is added to runtime padding. Caller guarantees in-bounds,
    chroma-aligned crop, positive dst sizes, nonnegative pads, legal scale,
    and final dimensions equal size. These values are not checked in IR.
    A zero crop tuple (0,0,0,0) selects the full input. UINT8 planes yield
    signed INT8 planar YUV444. Feature-map dynamic crop (fmt=None) has no
    supported native contract here; use Resize for ordinary feature resizing.
    """

    size: int | tuple[int, int]
    fmt: Literal["yuv420", "yuv422", "yuv444"] | None = None
    pad_size: tuple[int, int, int, int] = (0, 0, 0, 0)
    pad_value: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", _spatial(self.size, 2, "size"))
        if self.fmt not in (None, "yuv420", "yuv422", "yuv444"):
            raise ValueError("fmt must be None, yuv420, yuv422 or yuv444")
        _integers(self.pad_size, 4, "pad_size", 0, 4096)
        _integers(self.pad_value, 3, "pad_value", -128, 127)
        if self.fmt is None and any((*self.pad_size, *self.pad_value)):
            raise ValueError("padding requires a YUV fmt")
        if self.fmt is not None and max(self.size) > 4096:
            raise ValueError("native output height/width must be <=4096")
        if self.size[0] <= self.pad_size[0] + self.pad_size[2] or self.size[1] <= self.pad_size[1] + self.pad_size[3]:
            raise ValueError("static padding leaves no resized region")

    @operation(_mlir.lower_dynamic_image_resize)
    def __call__(self, x: Tensor, crop_info: Tensor, uv: Tensor | None = None) -> Tensor: ...
