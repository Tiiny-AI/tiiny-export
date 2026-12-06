"""Inference embedding lookup with externally owned checkpoint weights."""

from dataclasses import dataclass

from ..backends.mlir import embedding as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight
from ._validation import _positive


@dataclass(frozen=True)
class Embedding:
    """Gather FP16 rows for scalar or positive-rank INT32 indices in [0, num_embeddings).

    padding_idx is metadata for checkpoint/training compatibility: lookup returns
    that stored row unchanged. No initialization, zeroing, gradient handling or
    max_norm mutation is performed. Bounds are a caller precondition.
    """

    num_embeddings: int
    embedding_dim: int
    padding_idx: int | None = None

    def __post_init__(self) -> None:
        _positive(self.num_embeddings, "num_embeddings")
        _positive(self.embedding_dim, "embedding_dim")
        if self.num_embeddings > 2**31 - 1:
            raise ValueError("num_embeddings must fit INT32 indexing")
        if self.padding_idx is not None:
            if type(self.padding_idx) is not int or not -self.num_embeddings <= self.padding_idx < self.num_embeddings:
                raise ValueError("padding_idx must be an integer within the embedding table")
            object.__setattr__(self, "padding_idx", self.padding_idx % self.num_embeddings)

    @operation(_mlir.lower_embedding)
    def __call__(self, indices: Tensor, weight: Tensor | Weight) -> Tensor: ...
