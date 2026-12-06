"""MLIR implementations for _chunk_scan operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape
from ...ops._lut import _exp_table


def lower_chunk_scan_apply(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    k_cumdecay: ir.Value,
    decay_mask: ir.Value,
    mask_incl: ir.Value,
    g: ir.Value,
    initial_state: ir.Value,
    *,
    delta_rule: bool,
) -> ir.Value:
    q = f16_shape(query)
    if len(q) != 5:
        raise ValueError("ChunkScan query must be [B,H,N,CS,Dk]")
    prefix = (q[0], self.num_heads, self.num_chunks, self.chunk_size)
    if q != (*prefix, self.k_head_dim):
        raise ValueError("ChunkScan query dimensions must match constructor attributes")
    for name, operand, expected in (
        ("key", key, q),
        ("value", value, (*prefix, self.v_head_dim)),
        ("k_cumdecay", k_cumdecay, q),
        ("decay_mask", decay_mask, (*prefix, self.chunk_size)),
        ("mask_incl", mask_incl, (self.chunk_size, self.chunk_size)),
        ("g", g, prefix),
        ("initial_state", initial_state, (q[0], self.num_heads, self.k_head_dim, self.v_head_dim)),
    ):
        if f16_shape(operand) != expected:
            raise ValueError(f"ChunkScan {name} must have shape {expected}")
    if not isinstance(initial_state, ir.BlockArgument):
        raise ValueError("ChunkScan initial_state must be a writable graph/block input, not a temporary or constant")
    return xh2.GdrChunkScanOp(
        value.type,
        query,
        key,
        value,
        k_cumdecay,
        decay_mask,
        mask_incl,
        g,
        initial_state,
        _exp_table(),
        self.chunk_size,
        self.v_head_dim,
        self.k_head_dim,
        self.num_heads,
        self.num_chunks,
        delta_rule=delta_rule,
    ).result
