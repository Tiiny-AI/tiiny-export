"""Native gathers with static shape checks and runtime INT32 indices.

GatherElements indices must be nonnegative; GatherND also normalizes negative
coordinates. Callers guarantee bounds; wrappers validate metadata, not payloads.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import indexing as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._index_shape)
def _index_shape(indices: Tensor) -> tuple[int, ...]: ...


@operation(_mlir.gather_elements)
def gather_elements(x: Tensor, indices: Tensor, dim: int = 0) -> Tensor:
    """torch.gather-style element selection; output has the indices shape."""
    ...


@dataclass(frozen=True)
class GatherElements:
    dim: int = 0

    @operation(_mlir.lower_gather_elements)
    def __call__(self, x: Tensor, indices: Tensor) -> Tensor: ...


@operation(_mlir.gather_nd)
def gather_nd(x: Tensor, indices: Tensor, batch_dims: int = 0) -> Tensor:
    """Select slices with index tuples; preserve shared leading batch dimensions.

    Uses native GatherND. Coordinates must lie in [-axis_size,axis_size);
    native lowering owns index placement and negative-coordinate handling.
    """
    ...


@dataclass(frozen=True)
class GatherND:
    batch_dims: int = 0

    @operation(_mlir.lower_gather_nd)
    def __call__(self, x: Tensor, indices: Tensor) -> Tensor: ...


@operation(_mlir.batch_gather)
def batch_gather(x: Tensor, indices: Tensor, *, num_logits_to_keep: int = 1) -> Tensor:
    """xhquant token selection for [batch, sequence, channels] tensors.

    For multiple batches, indices is [batch] or a shared [1] position. For
    batch=1, a vector of positions is allowed. Positions must be in bounds.
    """
    ...


@dataclass(frozen=True)
class BatchGather:
    num_logits_to_keep: int = 1

    @operation(_mlir.lower_batch_gather)
    def __call__(self, x: Tensor, indices: Tensor) -> Tensor: ...
