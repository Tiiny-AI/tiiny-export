"""MLIR implementations for gdr operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape
from ...ops._lut import _exp_table


def lower_gdr_recurrent_scan(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    g: ir.Value,
    beta: ir.Value,
    initial_state: ir.Value,
) -> ir.Value:
    q, k, v, gate, rate, state = (f16_shape(x) for x in (query, key, value, g, beta, initial_state))
    if len(k) != 4 or len(v) != 4 or q != k or k[2] != 1 or k[:3] != v[:3]:
        raise ValueError("GDR query/key must match [B,H,1,Dk], value must be [B,H,1,Dv]")
    if gate != k[:3] or rate != k[:3]:
        raise ValueError("GDR g and beta must be [B,H,1]")
    if state != (*k[:2], k[3], v[3]):
        raise ValueError("GDR initial_state must be [B,H,Dk,Dv]")
    return xh2.GdrRecurrentScanStateOp(
        initial_state.type, key, value, g, beta, initial_state, _exp_table(), sequence_length=1
    ).result


def lower_gdr_chunk_scan(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    k_cumdecay: ir.Value,
    decay_mask: ir.Value,
    mask_incl: ir.Value,
    g: ir.Value,
    initial_state: ir.Value,
) -> ir.Value:
    return self._apply(query, key, value, k_cumdecay, decay_mask, mask_incl, g, initial_state, delta_rule=True)
