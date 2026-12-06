"""One-hot construction from runtime indices and a static class count."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import one_hot as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import DType


@operation(_mlir.one_hot)
def one_hot(indices: Tensor, num_classes: int, *, axis: int = -1, dtype: DType = "int32") -> Tensor:
    """Encode [-num_classes, num_classes) indices using frontend negative indexing.

    Out-of-range entries produce zeros. No runtime bounds exception is emitted. INT64 output and
    data-dependent class-count inference are not supported by this static ABI.
    """
    ...


@dataclass(frozen=True)
class OneHot:
    num_classes: int
    axis: int = -1
    dtype: DType = "int32"

    @operation(_mlir.lower_one_hot)
    def __call__(self, indices: Tensor) -> Tensor: ...
