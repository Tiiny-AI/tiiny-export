"""Image resize with an explicit Y/UV ABI for the hardware image pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..backends.mlir import image_resize as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._validation import _spatial


def _integers(values: tuple[int, ...], length: int, name: str, low: int, high: int) -> None:
    if len(values) != length or any(type(v) is not int or not low <= v <= high for v in values):
        raise ValueError(f"{name} requires {length} integers in [{low},{high}]")


@operation(_mlir._yuv_shape)
def _yuv_shape(x: Tensor, uv: Tensor, fmt: str) -> tuple[int, int, int, int, int]: ...


@dataclass(frozen=True)
class ImageResize:
    """FP16 NCHW feature input, or UINT8 Y[B,H,W] / UV[B,h,w,2].

    With fmt specified, returns signed INT8 YUV444 [B,3,Hout,Wout].
    Integer conversion subtracts 128 before padding; pad_value is signed.
    Raw RGB conversion, mean/std normalization and scale-only sizing are not
    provided. Output size specifies the resized region, excluding padding.
    """

    size: int | tuple[int, int]
    resize_mode: Literal["nearest", "bilinear"] = "nearest"
    align_corners: bool = False
    fmt: Literal["yuv420", "yuv422", "yuv444"] | None = None
    crop_size: tuple[int, int] = (0, 0)
    crop_offset: tuple[int, int] = (0, 0)
    pad_size: tuple[int, int, int, int] = (0, 0, 0, 0)
    pad_value: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", _spatial(self.size, 2, "size"))
        if self.fmt not in (None, "yuv420", "yuv422", "yuv444"):
            raise ValueError("fmt must be None, yuv420, yuv422 or yuv444")
        if type(self.align_corners) is not bool:
            raise TypeError("align_corners must be bool")
        if self.resize_mode not in ("nearest", "bilinear"):
            raise ValueError("unsupported ImageResize interpolation mode")
        if self.align_corners and self.resize_mode != "bilinear":
            raise ValueError("align_corners requires bilinear interpolation")
        _integers(self.crop_size, 2, "crop_size", 0, 4096)
        _integers(self.crop_offset, 2, "crop_offset", 0, 4096)
        _integers(self.pad_size, 4, "pad_size", 0, 4096)
        _integers(self.pad_value, 3, "pad_value", -128, 127)
        if 0 in self.crop_size and self.crop_size != (0, 0):
            raise ValueError("crop_size must be positive or (0,0)")
        if self.fmt is None:
            if any((*self.crop_size, *self.crop_offset, *self.pad_size, *self.pad_value)):
                raise ValueError("crop/pad options require a YUV fmt")
        else:
            if self.align_corners and min(self.size) == 1:
                raise ValueError("native YUV align_corners requires output axes >1")
            if (self.pad_size[0] + self.pad_size[2]) and (self.pad_size[1] + self.pad_size[3]):
                raise ValueError("native image resize can pad height or width, not both")

    @operation(_mlir.lower_image_resize)
    def __call__(self, x: Tensor, uv: Tensor | None = None) -> Tensor: ...
