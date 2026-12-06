"""MLIR implementations for softmax operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, reshape
from ...ops._lut import _softmax_exp_table
from ...ops.tensor import _axis


def _native_softmax(
    x: ir.Value,
    dim: int,
    *,
    history: ir.Value | None = None,
    sink: ir.Value | None = None,
    saturate: bool = False,
    exp_scale: float = 1.0,
) -> ir.Value:
    if type(saturate) is not bool:
        raise TypeError("saturate must be bool")
    shape = f16_shape(x)
    axis = _axis(dim, len(shape))

    kind = "normal"
    if history is not None:
        if len(shape) < 2 or axis != len(shape) - 1:
            raise ValueError("MaskedSoftmax requires rank >= 2 and the last axis")
        length_type = ir.RankedTensorType(history.type)
        if tuple(length_type.shape) != (1,) or length_type.element_type not in (
            ir.IntegerType.get_signed(8),
            ir.IntegerType.get_signed(16),
            ir.IntegerType.get_signed(32),
        ):
            raise ValueError("MaskedSoftmax history must be a signed INT8/16/32 tensor of shape [1]")
        kind = "masked" if sink is None else "sinks_masked"
    if sink is not None:
        sink_shape = f16_shape(sink)
        reduced = tuple(1 if i == axis else size for i, size in enumerate(shape))
        padded = (1,) * (len(shape) - len(sink_shape)) + sink_shape
        if len(padded) != len(shape) or any(a not in (1, b) for a, b in zip(padded, reduced)):
            raise ValueError("sink must broadcast to the softmax reduced shape (one sink per row)")
        if padded != sink_shape:
            sink = reshape(sink, padded)
    return xh2.SoftmaxOp(
        x.type,
        x,
        ir.Attribute.parse(f"#xh2<softmax {kind}>"),
        axis,
        table=_softmax_exp_table(exp_scale),
        old_cache_length=history,
        sink=sink,
        saturate=saturate,
    ).result


def lower_softmax(self, x: ir.Value) -> ir.Value:
    from ...ops.softmax import _native_softmax

    return _native_softmax(x, self.dim, saturate=self.saturate, exp_scale=self.exp_scale)


def lower_log_softmax(self, x: ir.Value) -> ir.Value:
    from ...ops.softmax import log_softmax

    return log_softmax(x, self.dim, saturate=self.saturate)
