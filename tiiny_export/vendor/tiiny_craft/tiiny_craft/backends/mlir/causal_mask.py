"""MLIR implementations for causal_mask operator declarations."""

from __future__ import annotations

from math import prod

from mlir_hmcc import ir

from ...ir.tensor import f16_shape, reshape, shape_of
from ...ops.binary import add
from ...ops.comparison import less
from ...ops.creation import arange, full


def causal_mask(x: ir.Value, valid_length: ir.Value | int) -> ir.Value:
    """Return INT8 mask; one means key > query + history length.

    Runtime lengths must fit INT32 after adding the query position. Lengths
    may be negative (including fully masked rows), matching the source formula.
    """
    shape = f16_shape(x)
    rank = len(shape)
    if rank < 3:
        raise ValueError("TriuMask requires batch, query and key dimensions (rank >= 3)")
    batch, queries, keys = shape[0], shape[-2], shape[-1]
    if max(queries, keys) > 2**31 - 1:
        raise ValueError("TriuMask query/key dimensions exceed INT32")
    if type(valid_length) is int:
        if batch != 1:
            raise ValueError("TriuMask scalar valid_length requires batch=1, matching xhquant")
        if not -(2**31) <= valid_length <= 2**31 - queries:
            raise ValueError("TriuMask length plus query position must fit INT32")
        valid_length = full((1,), valid_length, "int32")
    elif not isinstance(valid_length, ir.Value):
        raise TypeError("TriuMask valid_length must be an IR value or static Python int")
    if prod(shape_of(valid_length)) != batch or valid_length.type.element_type != ir.IntegerType.get_signed(32):
        raise ValueError("TriuMask valid_length must contain one INT32 value per batch")
    lengths = reshape(valid_length, (batch,) + (1,) * (rank - 1))
    query = reshape(arange(queries), (1,) * (rank - 2) + (queries, 1))
    key = reshape(arange(keys), (1,) * (rank - 1) + (keys,))
    return less(add(query, lengths), key)


def lower_triu_mask(self, x: ir.Value, valid_length: ir.Value | int) -> ir.Value:
    from ...ops.causal_mask import triu_mask

    return triu_mask(x, valid_length)
