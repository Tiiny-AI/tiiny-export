"""Parameter-owning embedding module; SDK capture owns the table payload."""


from ..ops.embedding import Embedding as EmbeddingOp
from ..types import Tensor
from .module import Module
from .parameters import Parameter


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, *, padding_idx: int | None = None) -> None:
        self._operator = EmbeddingOp(num_embeddings, embedding_dim, padding_idx)
        self.weight = Parameter((num_embeddings, embedding_dim))

    def forward(self, indices: Tensor) -> Tensor:
        return self._operator(indices, self.weight.value())

    def __call__(self, indices: Tensor) -> Tensor:
        return self.forward(indices)
