"""MLIR implementations for mamba1 operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, reshape, transpose
from ...ops._lut import _mamba1_exp_table
from ...ops.binary import _prepare_operands
from ...ops.shape import expand
from ...ops.tensor import Slice, concat
from ...weights.specs import Weight, resolve_weight


def _vp(lhs: ir.Value, rhs: ir.Value, kind: hmir.BinaryType) -> ir.Value:
    args = _prepare_operands(lhs, rhs, broadcast=True)
    output = ir.RankedTensorType.get(args.shape, ir.F16Type.get())
    return hmir.BinaryOp(output, args.lhs, args.rhs, kind, saturate=False).result


def lower_mamba1_selective_scan(
    self,
    x: ir.Value,
    dt: ir.Value,
    A: ir.Value | Weight,
    B: ir.Value,
    C: ir.Value,
    D: ir.Value | Weight,
    initial_state: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    a, d = resolve_weight(A), resolve_weight(D)
    xs, ashape = f16_shape(x), f16_shape(a)
    if len(xs) != 3 or len(ashape) != 2:
        raise ValueError("Mamba1 requires x [B,T,D] and A [D,N]")
    batch, length, channels = xs
    size = ashape[-1]
    for name, value, expected in (
        ("dt", dt, xs),
        ("A", a, (channels, size)),
        ("B", B, (batch, length, size)),
        ("C", C, (batch, length, size)),
        ("D", d, (channels,)),
        ("initial_state", initial_state, (batch, channels, size)),
    ):
        if f16_shape(value) != expected:
            raise ValueError(f"Mamba1 {name} must have shape {expected}")
    a = reshape(a, (1, 1, channels, size))
    d = reshape(d, (1, 1, channels))
    state = reshape(initial_state, (batch, 1, channels, size))
    lut = _mamba1_exp_table()
    reverse = self.direction == "reverse"
    chunks = [(start, min(start + self.chunk_size, length)) for start in range(0, length, self.chunk_size)]
    if reverse:
        chunks = [(max(0, end - self.chunk_size), end) for end in range(length, 0, -self.chunk_size)]
    outputs: list[ir.Value] = []
    for start, end in chunks:
        count = end - start
        xc, dc = Slice(1, start, end)(x), Slice(1, start, end)(dt)
        gate = _vp(reshape(dc, (batch, count, channels, 1)), a, hmir.BinaryType.Mul)
        decay = xh2.LutOp(gate.type, gate, lut).result
        update = _vp(
            reshape(_vp(dc, xc, hmir.BinaryType.Mul), (batch, count, channels, 1)),
            reshape(Slice(1, start, end)(B), (batch, count, 1, size)),
            hmir.BinaryType.Mul,
        )
        coefficient = expand(reshape(Slice(1, start, end)(C), (batch, count, 1, size)), (batch, count, channels, size))
        packed = xh2.SelectiveScanReadoutOp(
            ir.RankedTensorType.get((batch, count + size, channels), ir.F16Type.get()),
            transpose(decay, (0, 1, 3, 2)),
            transpose(update, (0, 1, 3, 2)),
            transpose(state, (0, 1, 3, 2)),
            transpose(coefficient, (0, 1, 3, 2)),
            reverse=reverse,
        ).result
        state = transpose(reshape(Slice(1, count, count + size)(packed), (batch, 1, size, channels)), (0, 1, 3, 2))
        outputs.append(_vp(Slice(1, 0, count)(packed), _vp(xc, d, hmir.BinaryType.Mul), hmir.BinaryType.Add))
    if reverse:
        outputs.reverse()
    return concat(outputs, 1), reshape(state, (batch, channels, size))
