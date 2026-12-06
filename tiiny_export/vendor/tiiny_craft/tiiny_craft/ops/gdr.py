"""Native single-token Gated Delta Rule state update."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..backends.mlir import gdr as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._chunk_scan import _ChunkScan


@dataclass(frozen=True)
class GDRRecurrentScan:
    """Update FP16 [B,H,Dk,Dv] state; query is compatibility metadata.

    Q/K/V are [B,H,1,D], gates g/beta are [B,H,1]. g contains log decay,
    not exp(g). Multi-token calls and output_all_states are intentionally absent
    from the native production contract; loop in the caller with returned state.
    """

    sequence_length: int = 1
    output_all_states: bool = False
    returns_core_attn: ClassVar[bool] = False
    returns_state: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if type(self.sequence_length) is not int or self.sequence_length != 1:
            raise ValueError("GDRRecurrentScan only supports sequence_length=1")
        if self.output_all_states is not False:
            raise ValueError("GDRRecurrentScan only supports output_all_states=False")

    @operation(_mlir.lower_gdr_recurrent_scan)
    def __call__(
        self, query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor
    ) -> Tensor: ...


@dataclass(frozen=True)
class GDRChunkScan(_ChunkScan):
    """GDR attention with delta correction and writable state input.

    Cache writeback validation currently fails in the interpreter; see README.
    """

    @operation(_mlir.lower_gdr_chunk_scan)
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        k_cumdecay: Tensor,
        decay_mask: Tensor,
        mask_incl: Tensor,
        g: Tensor,
        initial_state: Tensor,
    ) -> Tensor: ...
