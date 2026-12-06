"""MLIR implementations for image_resize operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape
from ...ops.resize import Resize


def _yuv_shape(x: ir.Value, uv: ir.Value, fmt: str) -> tuple[int, int, int, int, int]:
    yt, uvt = ir.RankedTensorType(x.type), ir.RankedTensorType(uv.type)
    ys, uvs = tuple(yt.shape), tuple(uvt.shape)
    uint8 = ir.IntegerType.get_unsigned(8)
    if yt.element_type != uint8 or uvt.element_type != uint8:
        raise TypeError("Y and UV inputs must be UINT8")
    if len(ys) != 3 or min(ys) <= 0:
        raise ValueError("Y must have positive shape [B,H,W]")
    batch, height, width = ys
    dh, dw = (2, 2) if fmt == "yuv420" else (1, 2) if fmt == "yuv422" else (1, 1)
    if height % dh or width % dw or uvs != (batch, height // dh, width // dw, 2):
        raise ValueError("UV shape does not match the YUV subsampling format")
    return batch, height, width, dh, dw


def lower_image_resize(self, x: ir.Value, uv: ir.Value | None = None) -> ir.Value:
    if self.fmt is None:
        if uv is not None or len(f16_shape(x)) != 4:
            raise ValueError("feature ImageResize requires one FP16 NCHW input")
        return Resize(self.size, resize_mode=self.resize_mode, align_corners=self.align_corners)(x)
    if uv is None:
        raise ValueError("YUV ImageResize requires explicit Y and UV inputs")
    batch, height, width, dh, dw = _yuv_shape(x, uv, self.fmt)
    ch, cw = self.crop_size if self.crop_size != (0, 0) else (height, width)
    top, left = self.crop_offset
    if top + ch > height or left + cw > width:
        raise ValueError("crop exceeds input image")
    if top % dh or ch % dh or left % dw or cw % dw:
        raise ValueError("crop must respect chroma subsampling boundaries")
    oh, ow = self.size
    if ch > 4096 or cw > 1024 or oh > 4096 or ow > 1024:
        raise ValueError("native crop/destination exceeds height 4096 or width 1024")
    scales: list[int] = []
    coords: list[int] = []
    for source, target in ((ch, oh), (cw, ow)):
        scale = (
            ((source - 1) * 65536 + target - 1) // (target - 1)
            if self.align_corners
            else (source * 65536 + target) // target
        )
        coord = 0 if self.align_corners else scale // 2 + 32768
        scales.append((scale >> 4) << 4)
        coords.append((coord >> 4) << 4)
    if any(not 4096 <= scale <= 2097152 for scale in scales):
        raise ValueError("native resize output/input ratio must be in [1/32,16]")
    plh, plw, phh, phw = self.pad_size
    output = ir.RankedTensorType.get((batch, 3, oh + plh + phh, ow + plw + phw), ir.IntegerType.get_signed(8))
    coding = getattr(xh2.ResizeCodingFormat, f"{self.fmt.upper()}SP_to_YUV444PLAN_SM")
    return xh2.ImageResizeOp(
        output,
        x,
        uv,
        coding,
        oh,
        ow,
        self.resize_mode,
        ir.DenseI64ArrayAttr.get(scales + coords),
        ir.DenseI64ArrayAttr.get([*self.pad_size, *self.pad_value]),
        crop_offset_h=top,
        crop_offset_w=left,
        crop_h=ch,
        crop_w=cw,
    ).result
