"""Causal masks from runtime per-batch history lengths."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import causal_mask as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .creation import full
from .tensor import where
from .tensor_core import shape_of


@operation(_mlir.causal_mask)
def causal_mask(x: Tensor, valid_length: Tensor | int) -> Tensor:
    """Return INT8 mask; one means key > query + history length.

    Runtime lengths must fit INT32 after adding the query position. Lengths
    may be negative (including fully masked rows), matching the source formula.
    """
    ...


def triu_mask(x: Tensor, valid_length: Tensor | int) -> Tensor:
    mask = causal_mask(x, valid_length)
    negative_infinity = full((1,) * len(shape_of(x)), float("-inf"), "float16")
    return where(mask, negative_infinity, x)


@dataclass(frozen=True)
class TriuMask:
    """dim is compatibility metadata; the last two axes are query/key."""

    dim: int = -1

    def __post_init__(self) -> None:
        if type(self.dim) is not int:
            raise TypeError("TriuMask dim must be an integer")

    @staticmethod
    def gen_mask(x: Tensor, valid_length: Tensor | int) -> Tensor:
        return causal_mask(x, valid_length)

    @operation(_mlir.lower_triu_mask)
    def __call__(self, x: Tensor, valid_length: Tensor | int) -> Tensor: ...
