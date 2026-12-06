"""Dense FlashAttention following HMCC's XH2 frontend operand contract."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import flash_attention as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .attention import ScaledDotProductAttention


@operation(_mlir._pack_cache)
def _pack_cache(value: Tensor, bits: int, axis: int) -> Tensor: ...


@dataclass(frozen=True)
class FlashAttention:
    """Native BHSD attention; runtime lengths are shared INT32[1], batch=1.

    Causal attention requires both past/current lengths. Non-causal attention
    with lengths uses full_valid_kv (the entire K/V capacity is valid), not a
    compact KV prefix. Non-causal attention with a mask and both lengths selects
    a masked static prefix; its mask must exclude the invalid cache suffix.
    Static non-causal attention without lengths accepts a rank-4 mask.
    Static dense attention accepts a separate finite, additive ``bias``.
    Torch adds bias once; MLIR halves it before combining it with the native
    mask, which HMCC adds twice for saturation. Visibility masks are unchanged.
    Causal attention without sliding also accepts explicit G32E8 HMFP8 K/V;
    those inputs stay packed through the native attention operation.
    The caller guarantees valid runtime lengths. No padded-row zeroing is added.
    """

    num_heads: int = 8
    scale: float | None = None
    num_kv_heads: int | None = None
    is_causal: bool = True
    sliding_window: int | None = None
    q_bits: int = 8
    k_bits: int = 8
    v_bits: int = 8
    p_bits: int = 8
    sparse_mode: str | None = None
    sparse_prefix_length: int = 0
    sparse_query_block_size: int = 512
    sparse_kv_block_size: int = 512
    query_tile_size: int | None = None
    kv_tile_size: int | None = None
    softmax_exp_scale: float = 1.0

    def __post_init__(self) -> None:
        kv = self.num_heads if self.num_kv_heads is None else self.num_kv_heads
        if type(self.num_heads) is not int or type(kv) is not int or min(self.num_heads, kv) <= 0:
            raise ValueError("attention head counts must be positive integers")
        if self.num_heads % kv:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if type(self.is_causal) is not bool:
            raise TypeError("is_causal must be bool")
        if self.sliding_window is not None and (type(self.sliding_window) is not int or self.sliding_window < -1):
            raise ValueError("sliding_window must be -1 or nonnegative")
        for bits in (self.q_bits, self.k_bits, self.v_bits, self.p_bits):
            if type(bits) is not int or bits not in (8, 16):
                raise ValueError("attention precision bits must be 8 or 16")
        ScaledDotProductAttention(self.scale)
        for name, grain in (("query_tile_size", 32), ("kv_tile_size", 64)):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0 or value % grain):
                raise ValueError(f"{name} must be a positive multiple of {grain}")
        if (self.query_tile_size is not None or self.kv_tile_size is not None) and (
            self.is_causal or self.sparse_mode is not None
        ):
            raise ValueError("explicit tile sizes require dense static non-causal attention")
        if self.sparse_mode not in (None, "grouped_q_topp"):
            raise ValueError("supported sparse attention mode is grouped_q_topp")
        if self.sparse_mode is not None:
            if self.is_causal or self.sliding_window is not None or self.num_heads % 4:
                raise ValueError("sparse attention requires non-causal attention with heads divisible by four")
            if type(self.sparse_prefix_length) is not int or self.sparse_prefix_length < 0:
                raise ValueError("sparse prefix must be a nonnegative integer")
            if self.sparse_query_block_size not in range(32, 1025, 32) or self.sparse_kv_block_size not in (512, 1024):
                raise ValueError("invalid sparse attention block sizes")
        elif self.sparse_prefix_length or self.sparse_query_block_size != 512 or self.sparse_kv_block_size != 512:
            raise ValueError("sparse attributes require sparse_mode")

    @operation(_mlir.lower_flash_attention)
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        past_seq_length: Tensor | None = None,
        current_input_length: Tensor | None = None,
        mask: Tensor | None = None,
        bias: Tensor | None = None,
        sink: Tensor | None = None,
        requested_p: Tensor | None = None,
    ) -> Tensor: ...
