"""MLIR implementations for parametric operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import f16_shape
from ...ops.binary import _binary
from ...ops.lut import LUTTable
from ...weights.specs import Weight, resolve_weight


def prelu(x: ir.Value, slope: ir.Value | Weight) -> ir.Value:
    """ONNX-style broadcast slope; no implicit channel-axis interpretation."""
    shape = f16_shape(x)
    slope = resolve_weight(slope)
    slope_shape = f16_shape(slope)
    padded = (1,) * (len(shape) - len(slope_shape)) + slope_shape
    if len(padded) != len(shape) or any(a not in (1, b) for a, b in zip(padded, shape)):
        raise ValueError("PReLU slope must broadcast to the input without expanding its shape")
    return _binary(x, slope, hmir.BinaryType.PReLU, broadcast=True)


def lower_celu(self, x: ir.Value) -> ir.Value:
    from ...ops.parametric import celu

    return celu(x, self.alpha)


def lower_thresholded_relu(self, x: ir.Value) -> ir.Value:
    from ...ops.parametric import thresholded_relu

    return thresholded_relu(x, self.alpha)


def lower_shrink(self, x: ir.Value) -> ir.Value:
    from ...ops.parametric import shrink

    return shrink(x, self.bias, self.lambd)


def lower_p_re_lu(self, x: ir.Value, slope: ir.Value | Weight) -> ir.Value:
    from ...ops.parametric import prelu

    return prelu(x, slope)


def lower_inverse_sigmoid(self, x: ir.Value, table: LUTTable | ir.Value) -> ir.Value:
    from ...ops.parametric import inverse_sigmoid

    return inverse_sigmoid(x, table)
