"""Native causal softmax; masking and sink handling belong to HMCC."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import masked_softmax as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.masked_softmax)
def masked_softmax(
    x: Tensor, past_kv_length: Tensor | int, dim: int = -1, *, sinks: Tensor | None = None, saturate: bool = False
) -> Tensor:
    """Causal native Softmax with one shared nonnegative history length.

    The caller guarantees history plus query length fits the key capacity.
    Segmented lengths and sliding windows are not this IR's ABI.
    """
    ...


@dataclass(frozen=True)
class MaskedSoftmax:
    dim: int = -1
    saturate: bool = field(default=False, kw_only=True)

    @operation(_mlir.lower_masked_softmax)
    def __call__(self, x: Tensor, past_kv_length: Tensor | int) -> Tensor: ...


@dataclass(frozen=True)
class SinksMaskedSoftmax:
    dim: int = -1
    saturate: bool = field(default=False, kw_only=True)

    @operation(_mlir.lower_sinks_masked_softmax)
    def __call__(self, x: Tensor, past_kv_length: Tensor | int, sinks: Tensor | None = None) -> Tensor: ...
