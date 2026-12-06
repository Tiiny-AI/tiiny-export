"""Shared native GDR/Mamba2 chunk shape and cache contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..backends.mlir import _chunk_scan as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class _ChunkScan:
    """Native chunk attention with in-place update of a writable state input.

    Returns attention only. initial_state must be a block argument backed by a
    writable runtime cache; aliasing and cache lifetime belong to the caller.
    Scalar per-head gates only; KDA is not exposed by this shared builder.
    Interpreter cache-writeback validation currently fails; see README before deployment.
    """

    num_chunks: int
    num_heads: int
    k_head_dim: int
    v_head_dim: int
    chunk_size: int = 64
    state_is_cache: ClassVar[bool] = True
    returns_state: ClassVar[bool] = False

    def __post_init__(self) -> None:
        from ._validation import _positive

        for name, value in (
            ("num_chunks", self.num_chunks),
            ("num_heads", self.num_heads),
            ("k_head_dim", self.k_head_dim),
            ("v_head_dim", self.v_head_dim),
            ("chunk_size", self.chunk_size),
        ):
            _positive(value, name)

    @operation(_mlir.lower_chunk_scan_apply)
    def _apply(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        k_cumdecay: Tensor,
        decay_mask: Tensor,
        mask_incl: Tensor,
        g: Tensor,
        initial_state: Tensor,
        *,
        delta_rule: bool,
    ) -> Tensor: ...
