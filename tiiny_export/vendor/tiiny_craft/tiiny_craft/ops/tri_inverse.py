"""Native block triangular solve for GDR attention."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import tri_inverse as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight


@dataclass(frozen=True)
class GDRBlockTriInverse:
    """Approximate (I - attn)^-1 using 2**neumann_series_length_exp terms per block.

    FP16 attn is [B,H,N,CS,CS]; eye has B*H*N*(CS/b)*b*b elements.
    Caller supplies identical identity matrices and block lower-triangular attn.
    Runtime values are not checked. Blocks larger than the series length need
    not yield an exact inverse, even for strictly lower-triangular input.
    """

    chunk_size: int = 64
    block_size: int = 8
    neumann_series_length_exp: int = field(default=3, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or not 1 <= self.chunk_size <= 64:
            raise ValueError("chunk_size must be an integer in [1,64]")
        if type(self.block_size) is not int or self.block_size <= 0 or self.chunk_size % self.block_size:
            raise ValueError("block_size must be a positive integer dividing chunk_size")
        if type(self.neumann_series_length_exp) is not int or self.neumann_series_length_exp <= 0:
            raise ValueError("neumann_series_length_exp must be a positive integer")

    @operation(_mlir.lower_gdr_block_tri_inverse)
    def __call__(self, attn: Tensor, eye_b_batched: Tensor | Weight) -> Tensor: ...
