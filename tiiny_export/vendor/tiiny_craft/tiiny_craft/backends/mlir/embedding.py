"""MLIR lowering of embedding operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir

from ...ir.tensor import f16_shape
from ...ops.tensor import Gather
from ...weights.specs import Weight, resolve_weight


def lower_embedding(self, indices: ir.Value, weight: ir.Value | Weight) -> ir.Value:
    weight = resolve_weight(weight)
    if f16_shape(weight) != (self.num_embeddings, self.embedding_dim):
        raise ValueError("embedding weight must have shape [num_embeddings, embedding_dim]")
    return Gather(0)(weight, indices)
