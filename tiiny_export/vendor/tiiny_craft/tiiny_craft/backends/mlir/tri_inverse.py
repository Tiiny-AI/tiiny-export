"""MLIR implementations for tri_inverse operator declarations."""

from __future__ import annotations

from math import prod

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, reshape
from ...ops.tensor import Slice
from ...weights.specs import Weight, resolve_weight


def lower_gdr_block_tri_inverse(self, attn: ir.Value, eye_b_batched: ir.Value | Weight) -> ir.Value:
    shape = f16_shape(attn)
    if len(shape) != 5 or shape[-2:] != (self.chunk_size, self.chunk_size):
        raise ValueError("attn must have shape [B,H,N,chunk_size,chunk_size]")
    batch, heads, chunks, size, _ = shape
    block = self.block_size
    count = size // block
    eye = resolve_weight(eye_b_batched)
    if prod(f16_shape(eye)) != batch * heads * chunks * count * block * block:
        raise ValueError("eye_b_batched must contain B*H*N*(chunk_size/block_size)*block_size**2 elements")
    eye = reshape(eye, (batch, heads * chunks, count, block, block))
    # Native ABI reuses one identity for all diagonal blocks of a matrix.
    eye = reshape(Slice(2, 0, 1)(eye), (batch, heads * chunks, block, block))
    matrix = reshape(attn, (batch, heads * chunks, size, size))
    result = xh2.SolveTrilOp(
        matrix.type,
        matrix,
        eye,
        block_size=block,
        neumann_series_length_exp=self.neumann_series_length_exp,
    ).result
    return reshape(result, shape)
