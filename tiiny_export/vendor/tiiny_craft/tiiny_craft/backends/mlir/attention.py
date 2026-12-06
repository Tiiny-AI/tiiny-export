"""MLIR implementations for attention operator declarations."""

from __future__ import annotations

from math import sqrt

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2
from mlir_hmcc.target import init_xh2

from ...ir.tensor import f16_shape, transpose
from ...ops._lut import _softmax_exp_table


def lower_scaled_dot_product_attention(
    self, query: ir.Value, key: ir.Value, value: ir.Value, mask: ir.Value | None = None
) -> ir.Value:
    shapes = [f16_shape(v) for v in (query, key, value)]
    if any(len(s) != 4 for s in shapes):
        raise ValueError("attention requires rank-4 Q/K/V")
    if self.layout == "BSHD":
        shapes = [(s[0], s[2], s[1], s[3]) for s in shapes]
    q, k, v = shapes
    if k != v or q[0] != k[0] or q[3] != k[3] or q[1] % k[1]:
        raise ValueError("Q/K/V require matching batch/head_dim, equal K/V shapes and Hq divisible by Hkv")
    if mask is not None:
        m = f16_shape(mask)
        target = (q[0], q[1], q[2], k[2])
        if len(m) != 4 or any(a not in (1, b) for a, b in zip(m, target)):
            raise ValueError("mask must be FP16 rank-4 broadcastable to [B,Hq,Sq,Sk]")
    if self.layout == "BSHD":
        query, key, value = (transpose(x, (0, 2, 1, 3)) for x in (query, key, value))
    # Flash-attention verification queries the target SRAM block size.
    init_xh2()
    scale = 1 / sqrt(q[3]) if self.scale is None else self.scale
    op = xh2.AttentionOp(
        output=query.type,
        q=query,
        k=key,
        v=value,
        table=_softmax_exp_table(),
        attention_mask=mask,
        is_static_attention=True,
        flash=True,
        kv_length_tile_size=64,
        query_length_tile_size=64,
        score_scale=ir.FloatAttr.get(ir.F16Type.get(), scale),
        q_bits=8,
        k_bits=8,
        v_bits=8,
        s_bits=8,
    )
    op.verify()
    result = op.output
    return transpose(result, (0, 2, 1, 3)) if self.layout == "BSHD" else result
