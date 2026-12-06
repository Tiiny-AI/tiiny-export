"""MLIR implementations for rnn operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmcc, hmir, xh2

from ...ir.tensor import f16_shape, reshape
from ...ops.binary import _prepare_operands
from ...ops.creation import arange
from ...ops.lut import LUTTable
from ...ops.tensor import Slice, concat, gather
from ...weights.specs import Weight, resolve_weight


def _binary(lhs: ir.Value, rhs: ir.Value, kind: hmir.BinaryType) -> ir.Value:
    operands = _prepare_operands(lhs, rhs, broadcast=True)
    output = ir.RankedTensorType.get(operands.shape, ir.F16Type.get())
    return hmir.BinaryOp(output, operands.lhs, operands.rhs, kind, saturate=False).result


def _reverse_time(value: ir.Value, axis: int) -> ir.Value:
    length = f16_shape(value)[axis]
    return gather(value, arange(length - 1, -1, -1), axis)


def lower_recurrent_scan_apply(
    self,
    x: ir.Value,
    W: ir.Value | Weight,
    R: ir.Value | Weight,
    Wb: ir.Value | Weight,
    Rb: ir.Value | Weight,
    initial_h: ir.Value,
    initial_c: ir.Value | None = None,
    *,
    sigmoid_table: LUTTable | ir.Value,
    tanh_table: LUTTable | ir.Value,
) -> tuple[ir.Value, ...]:
    sigmoid_table = sigmoid_table.packed() if isinstance(sigmoid_table, LUTTable) else sigmoid_table
    tanh_table = tanh_table.packed() if isinstance(tanh_table, LUTTable) else tanh_table
    if f16_shape(sigmoid_table) != (280,) or f16_shape(tanh_table) != (280,):
        raise ValueError("RNN activation tables must be packed FP16[280] or LUTTable")
    params = tuple(resolve_weight(v) for v in (W, R, Wb, Rb))
    shape = f16_shape(x)
    hs = f16_shape(initial_h)
    bidirectional = self.direction == "bidirectional"
    if len(shape) != 3 or len(hs) != (3 if bidirectional else 2):
        raise ValueError("RNN x must be [B,T,I] with direction-compatible hidden state")
    batch, length, width = shape
    hidden = hs[-1]
    prefix = (2,) if bidirectional else ()
    gates = 4 if initial_c is not None else 3
    states = (initial_h,) if initial_c is None else (initial_h, initial_c)
    expected = [(width, gates * hidden), (hidden, gates * hidden), (gates * hidden,), (gates * hidden,)]
    expected += [(batch, hidden)] * len(states)
    for value, target in zip((*params, *states), expected):
        if f16_shape(value) != prefix + target:
            raise ValueError(f"RNN parameter/state must have shape {prefix + target}")
    if self.batch_directions:
        backward_x = _reverse_time(x, 1)
        paired_x = concat(tuple(reshape(v, (1, *shape)) for v in (x, backward_x)), 0)
        paired = self._run(
            paired_x, *params, *states, reverse=False, sigmoid_table=sigmoid_table, tanh_table=tanh_table
        )
        if not self.output_sequence:
            return paired
        forward, backward = (reshape(Slice(0, i, i + 1)(paired[0]), (batch, length, hidden)) for i in range(2))
        sequence = concat((forward, _reverse_time(backward, 1)), -1)
        return (sequence, *paired[1:])
    branches: list[tuple[ir.Value, ...]] = []
    directions = (False, True) if bidirectional else (self.direction == "reverse",)
    for index, reverse in enumerate(directions):
        values = (*params, *states)
        if bidirectional:
            values = tuple(reshape(Slice(0, index, index + 1)(v), f16_shape(v)[1:]) for v in values)
        branches.append(self._run(x, *values, reverse=reverse, sigmoid_table=sigmoid_table, tanh_table=tanh_table))
    if not bidirectional:
        return branches[0]
    result: list[ir.Value] = []
    for index, (forward, backward) in enumerate(zip(*branches)):
        if self.output_sequence and index == 0:
            result.append(concat((forward, backward), -1))
        else:
            result.append(concat(tuple(reshape(v, (1, batch, hidden)) for v in (forward, backward)), 0))
    return tuple(result)


def lower_recurrent_scan_run(
    self,
    x: ir.Value,
    w: ir.Value,
    r: ir.Value,
    wb: ir.Value,
    rb: ir.Value,
    state: ir.Value,
    cell: ir.Value | None = None,
    *,
    reverse: bool,
    sigmoid_table: ir.Value,
    tanh_table: ir.Value,
) -> tuple[ir.Value, ...]:
    shape = f16_shape(x)
    batch_shape, length, width = shape[:-2], shape[-2], shape[-1]
    time_axis = len(batch_shape)
    if time_axis > 1:
        wb = reshape(wb, (*batch_shape[:-1], 1, f16_shape(wb)[-1]))
        rb = reshape(rb, (*batch_shape[:-1], 1, f16_shape(rb)[-1]))
    hidden = f16_shape(state)[-1]

    def matmul(a: ir.Value, b: ir.Value) -> ir.Value:
        left, right = f16_shape(a), f16_shape(b)
        output = (*np.broadcast_shapes(left[:-2], right[:-2]), left[-2], right[-1])
        return xh2.MatmulOp(ir.RankedTensorType.get(output, ir.F16Type.get()), a, b, bfp=hmcc.Pack.G32E8).result

    def sigmoid(value: ir.Value) -> ir.Value:
        return xh2.LutOp(value.type, value, sigmoid_table).result

    def tanh(value: ir.Value) -> ir.Value:
        return xh2.LutOp(value.type, value, tanh_table).result

    def add(a: ir.Value, b: ir.Value) -> ir.Value:
        return _binary(a, b, hmir.BinaryType.Add)

    def mul(a: ir.Value, b: ir.Value) -> ir.Value:
        return _binary(a, b, hmir.BinaryType.Mul)

    gate_count = 4 if cell is not None else 3
    recurrent_width = (4 if cell is not None else 3 if self.linear_before_reset else 2) * hidden
    rw = Slice(-1, 0, recurrent_width)(r)
    bias = Slice(-1, 0, recurrent_width)(rb)
    outputs: list[ir.Value] = []
    starts = list(range(0, length, self.chunk_size))
    for start in reversed(starts) if reverse else starts:
        count = min(self.chunk_size, length - start)
        inputs = reshape(Slice(time_axis, start, start + count)(x), (*batch_shape[:-1], batch_shape[-1] * count, width))
        projected = reshape(add(matmul(inputs, w), wb), (*batch_shape, count, gate_count * hidden))
        for token in reversed(range(count)) if reverse else range(count):
            gates = reshape(Slice(time_axis, token, token + 1)(projected), (*batch_shape, gate_count * hidden))
            recurrence = add(matmul(state, rw), bias)
            if cell is not None:
                combined = add(gates, recurrence)
                i, f, candidate, o = (Slice(-1, j * hidden, (j + 1) * hidden)(combined) for j in range(4))
                cell = add(mul(sigmoid(f), cell), mul(sigmoid(i), tanh(candidate)))
                state = mul(sigmoid(o), tanh(cell))
            else:
                zr = sigmoid(add(Slice(-1, 0, 2 * hidden)(gates), Slice(-1, 0, 2 * hidden)(recurrence)))
                z, reset = Slice(-1, 0, hidden)(zr), Slice(-1, hidden, 2 * hidden)(zr)
                if self.linear_before_reset:
                    candidate = mul(reset, Slice(-1, 2 * hidden, 3 * hidden)(recurrence))
                else:
                    candidate = add(
                        matmul(mul(reset, state), Slice(-1, 2 * hidden, 3 * hidden)(r)),
                        Slice(-1, 2 * hidden, 3 * hidden)(rb),
                    )
                candidate = tanh(add(Slice(-1, 2 * hidden, 3 * hidden)(gates), candidate))
                state = add(candidate, mul(z, _binary(state, candidate, hmir.BinaryType.Sub)))
            if self.output_sequence:
                outputs.append(reshape(state, (*batch_shape, 1, hidden)))
    if reverse:
        outputs.reverse()
    states = (state,) if cell is None else (state, cell)
    return (concat(outputs, time_axis), *states) if self.output_sequence else states


def lower_gru_scan(
    self,
    x: ir.Value,
    W: ir.Value | Weight,
    R: ir.Value | Weight,
    Wb: ir.Value | Weight,
    Rb: ir.Value | Weight,
    initial_h: ir.Value,
    *,
    sigmoid_table: LUTTable | ir.Value,
    tanh_table: LUTTable | ir.Value,
) -> tuple[ir.Value, ...]:
    return self._apply(x, W, R, Wb, Rb, initial_h, sigmoid_table=sigmoid_table, tanh_table=tanh_table)


def lower_lstm_scan(
    self,
    x: ir.Value,
    W: ir.Value | Weight,
    R: ir.Value | Weight,
    Wb: ir.Value | Weight,
    Rb: ir.Value | Weight,
    initial_h: ir.Value,
    initial_c: ir.Value,
    *,
    sigmoid_table: LUTTable | ir.Value,
    tanh_table: LUTTable | ir.Value,
) -> tuple[ir.Value, ...]:
    return self._apply(x, W, R, Wb, Rb, initial_h, initial_c, sigmoid_table=sigmoid_table, tanh_table=tanh_table)
