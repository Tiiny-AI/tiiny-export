"""MLIR implementations for mamba operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, reshape
from ...ops._lut import _exp_table


def lower_mamba2_recurrent_scan(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    g: ir.Value,
    state: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    shape = f16_shape(state)
    if len(shape) != 4:
        raise ValueError("Mamba2RecurrentScan state must be [B,H,Dk,Dv]")
    batch, heads, dk, dv = shape
    for name, operand, expected in (
        ("query", query, (batch, heads, 1, dk)),
        ("key", key, (batch, heads, 1, dk)),
        ("value", value, (batch, heads, 1, dv)),
        ("g", g, (batch, heads, 1)),
    ):
        if f16_shape(operand) != expected:
            raise ValueError(f"Mamba2RecurrentScan {name} must have shape {expected}")
    exp_g = xh2.LutOp(g.type, g, _exp_table()).result
    decay = reshape(exp_g, (batch, heads, 1, 1))
    key_column = reshape(key, (batch, heads, dk, 1))
    query_column = reshape(query, (batch, heads, dk, 1))

    def binary(lhs: ir.Value, rhs: ir.Value, kind: hmir.BinaryType) -> ir.Value:
        return hmir.BinaryOp(state.type, lhs, rhs, kind, saturate=False).result

    decayed = binary(state, decay, hmir.BinaryType.Mul)
    update = binary(key_column, value, hmir.BinaryType.Mul)
    final_state = binary(decayed, update, hmir.BinaryType.Add)
    readout = binary(final_state, query_column, hmir.BinaryType.Mul)
    output = xh2.ReduceOp(
        value.type, readout, [2], ir.Attribute.parse("#hmcc<reduce sum>"), keep_dim=True, saturate=False
    ).result
    return output, final_state


def lower_mamba2_chunk_scan(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    decay_mask: ir.Value,
    mask_incl: ir.Value,
    g_cumsum: ir.Value,
    state: ir.Value,
) -> ir.Value:
    # The unused k_cumdecay slot aliases key, matching the compiler frontend.
    return self._apply(query, key, value, key, decay_mask, mask_incl, g_cumsum, state, delta_rule=False)
