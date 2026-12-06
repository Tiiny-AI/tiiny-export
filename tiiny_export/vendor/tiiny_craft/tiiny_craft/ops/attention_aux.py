"""Additive attention masking and softmax with auxiliary sink logits."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import attention_aux as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .softmax import _native_softmax


@operation(_mlir.masked_add)
def masked_add(x: Tensor, mask: Tensor) -> Tensor:
    """QMaskedAdd export: two XH2 FP16 additions with frontend saturation."""
    ...


class MaskedAdd:
    @operation(_mlir.lower_masked_add)
    def __call__(self, x: Tensor, mask: Tensor) -> Tensor: ...


def sinks_softmax(x: Tensor, dim: int = -1, sinks: Tensor | None = None, *, saturate: bool = False) -> Tensor:
    """Native softmax with one broadcastable sink logit per reduced row."""
    return _native_softmax(x, dim, sink=sinks, saturate=saturate)


@dataclass(frozen=True)
class SinksSoftmax:
    dim: int = -1
    saturate: bool = field(default=False, kw_only=True)

    @operation(_mlir.lower_sinks_softmax)
    def __call__(self, x: Tensor, sinks: Tensor | None = None) -> Tensor: ...
