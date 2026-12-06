"""MLIR implementations for dynamic_image_resize operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ops.image_resize import _yuv_shape


def lower_dynamic_image_resize(self, x: ir.Value, crop_info: ir.Value, uv: ir.Value | None = None) -> ir.Value:
    if self.fmt is None:
        raise NotImplementedError(
            "DynamicImageResize requires an explicit YUV fmt; feature-map dynamic crop is unsupported. "
            "Use Resize for resizing without crop_info."
        )
    if uv is None:
        raise ValueError("YUV DynamicImageResize requires explicit Y and UV")
    batch, _, width, _, _ = _yuv_shape(x, uv, self.fmt)
    if width >= 2048 and width % 32:
        raise ValueError("native input widths >=2048 must be aligned to 32")
    info = ir.RankedTensorType(crop_info.type)
    shape = tuple(info.shape)
    if info.element_type != ir.IntegerType.get_signed(32):
        raise TypeError("crop_info must be INT32")
    if shape not in ((10,), (1, 10), (2, 10)):
        raise ValueError("crop_info must have shape [10], [1,10] or [2,10]")
    output_batch = batch
    if len(shape) == 2:
        output_batch = shape[0]
        if batch not in (1, output_batch):
            raise ValueError("batched crop_info requires one shared image or one image per row")
    output = ir.RankedTensorType.get((output_batch, 3, *self.size), ir.IntegerType.get_signed(8))
    coding = getattr(xh2.ResizeCodingFormat, f"{self.fmt.upper()}SP_to_YUV444PLAN_SM")
    return xh2.DynamicImageResizeOp(
        output=output,
        img=x,
        uv=uv,
        dyn_info=crop_info,
        coding_format=coding,
        interp_mode="bilinear",
        align_corners=False,
        padding_low=ir.DenseI64ArrayAttr.get(self.pad_size[:2]),
        padding_high=ir.DenseI64ArrayAttr.get(self.pad_size[2:]),
        pad_vals=ir.DenseI64ArrayAttr.get(self.pad_value),
    ).result
