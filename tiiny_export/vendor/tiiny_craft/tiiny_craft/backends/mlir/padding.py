"""MLIR implementations for padding operator declarations."""

from __future__ import annotations

import struct

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.tensor import Slice, concat


def lower_pad(self, x: ir.Value) -> ir.Value:
    shape = shape_of(x)
    if len(self.pads) > 2 * len(shape):
        raise ValueError("too many padding pairs for input rank")
    element = x.type.element_type
    if element == ir.F16Type.get():
        if abs(self.value) > 65504:
            raise ValueError("padding value is outside FP16 range")
        encoded = struct.unpack("<H", struct.pack("<e", self.value))[0]
    elif element == ir.F32Type.get():
        if abs(self.value) > float(np.finfo(np.float32).max):
            raise ValueError("padding value is outside FP32 range")
        encoded = struct.unpack("<I", struct.pack("<f", self.value))[0]
    elif isinstance(element, ir.IntegerType) and element.is_signed and element.width in (8, 16, 32):
        bound = 1 << (element.width - 1)
        if type(self.value) is not int or not -bound <= self.value < bound:
            raise ValueError("integer padding requires an in-range int value")
        encoded = self.value
    else:
        raise ValueError("Pad currently supports FP16/FP32 and signed INT8/16/32")
    low, high = [0] * len(shape), [0] * len(shape)
    for pair in range(len(self.pads) // 2):
        axis = len(shape) - pair - 1
        before, after = self.pads[2 * pair : 2 * pair + 2]
        low[axis], high[axis] = before, after
    if self.mode == "reflect" and any(max(a, b) >= size for a, b, size in zip(low, high, shape)):
        raise ValueError("reflect padding must be smaller than the input dimension")
    if self.mode == "circular":
        for axis, (size, before, after) in enumerate(zip(shape, low, high)):
            if max(before, after) > size:
                raise ValueError("circular padding must not wrap more than once around the dimension")
            pieces = []
            if before:
                pieces.append(Slice(axis, size - before, size)(x))
            pieces.append(x)
            if after:
                pieces.append(Slice(axis, 0, after)(x))
            if len(pieces) > 1:
                x = concat(pieces, axis)
        return x
    output = tuple(size + a + b for size, a, b in zip(shape, low, high))
    hmir.register_dialect(ir.Context.current)
    return hmir.PadOp(
        ir.RankedTensorType.get(output, element),
        x,
        ir.DenseI64ArrayAttr.get(low),
        ir.DenseI64ArrayAttr.get(high),
        encoded,
        pad_mode=ir.Attribute.parse(f"#hmir<pad_mode {'edge' if self.mode == 'replicate' else self.mode}>"),
    ).result
