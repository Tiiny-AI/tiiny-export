"""MLIR implementations for resize operator declarations."""

from __future__ import annotations

from math import floor

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, reshape, transpose


def lower_resize2d_apply(self, x: ir.Value) -> ir.Value:
    hmir.register_dialect(ir.Context.current)
    shape = f16_shape(x)
    if len(shape) != 4:
        raise ValueError("Resize2d expects a rank-4 tensor")
    if self.layout == "NCHW":
        x = transpose(x, (0, 2, 3, 1))
    n, h, w, c = f16_shape(x)
    oh, ow = self.size
    if self.align_corners and min(h, w, oh, ow) == 1:
        raise NotImplementedError("align_corners singleton axes have no supported native coordinate contract")
    scales = [(i - 1) / (o - 1) for i, o in zip((h, w), self.size)] if self.align_corners else [h / oh, w / ow]
    offsets = [s / 2 - 0.5 for s in scales] if self.mode == "bilinear" and not self.align_corners else [0.0, 0.0]
    encoded_factors = np.asarray(scales + offsets, dtype=np.float32).view(np.int32).astype(np.int64).tolist()
    result = xh2.FeatureResizeOp(
        ir.RankedTensorType.get((n, *self.size, c), ir.F16Type.get()),
        x,
        ir.Attribute.parse(f"#xh2<interpolation_mode {self.mode}>"),
        ir.DenseI64ArrayAttr.get(encoded_factors),
        origin_ih=h,
        origin_iw=w,
        align_corners=self.align_corners,
        saturate=self.saturate,
    ).result
    return transpose(result, (0, 3, 1, 2)) if self.layout == "NCHW" else result


def lower_resize2d(self, x: ir.Value) -> ir.Value:
    return self._apply(x)


def lower_resize(self, x: ir.Value) -> ir.Value:
    from ...ops.resize import Resize2d

    shape = f16_shape(x)
    if len(shape) not in (3, 4):
        raise ValueError("Resize requires NCHW or rank-three [B,T,F] input")
    speech = len(shape) == 3
    if speech:
        x = reshape(x, (shape[0], 1, *shape[-2:]))
    size = self.size
    if size is None:
        size = tuple(floor(d * s) for d, s in zip(shape[-2:], self.scale_factor))
        if min(size) < 1:
            raise ValueError("Resize scale_factor produces an empty output")
    result = Resize2d(size, self.resize_mode, bool(self.align_corners), saturate=self.saturate)(x)
    return reshape(result, (shape[0], *size)) if speech else result
