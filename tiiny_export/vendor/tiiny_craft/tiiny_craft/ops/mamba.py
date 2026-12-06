"""Single-token Mamba2 SSD with explicit state output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..backends.mlir import mamba as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._chunk_scan import _ChunkScan


@dataclass(frozen=True)
class Mamba2RecurrentScan:
    """FP16 SSD: S'=exp(g)*S+key^T*value; y=sum(S'*query^T, Dk).

    value contains the preprocessed dt*x. No delta rule, D*x skip term or
    cache mutation. query/key are [B,H,1,Dk], value [B,H,1,Dv], g [B,H,1].
    Returns (y, final_state); state has shape [B,H,Dk,Dv].
    """

    state_is_cache: ClassVar[bool] = False
    returns_state: ClassVar[bool] = True

    @operation(_mlir.lower_mamba2_recurrent_scan)
    def __call__(
        self, query: Tensor, key: Tensor, value: Tensor, g: Tensor, state: Tensor
    ) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class Mamba2ChunkScan(_ChunkScan):
    """Chunk SSD without delta correction; state must be a writable input.

    value is dt*x and g_cumsum is the per-chunk cumulative log decay. D*x and
    preprocessing stay outside. Returns attention only; native contract updates
    state in place. Interpreter cache writeback currently fails (see README).
    """

    @operation(_mlir.lower_mamba2_chunk_scan)
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        decay_mask: Tensor,
        mask_incl: Tensor,
        g_cumsum: Tensor,
        state: Tensor,
    ) -> Tensor:
        # The unused k_cumdecay slot aliases key, matching the compiler frontend.
        ...
