"""Embedding row lookup over a deferred checkpoint table."""

import torch
from torch.nn import functional as F

from ...ops.embedding import Embedding
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight


@register(Embedding.__call__)
def execute_embedding(
    context: Session, self, indices: torch.Tensor, weight: WeightRef | Weight | torch.Tensor
) -> torch.Tensor:
    if indices.dtype != torch.int32:
        raise ValueError("Embedding requires INT32 indices")
    context.check((indices >= 0) & (indices < self.num_embeddings), "Embedding indices are out of bounds")
    with context.acquire(weight, context.dtype or torch.float32) as table:
        if tuple(table.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError("Embedding table has an incompatible shape")
        return F.embedding(indices.long().clamp(0, self.num_embeddings - 1), table)
