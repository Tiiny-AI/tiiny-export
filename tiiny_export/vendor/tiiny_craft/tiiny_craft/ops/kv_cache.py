"""Native KV cache append, with explicit length inputs and optional write-back."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import kv_cache as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._length)
def _length(value: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class KVCache:
    """Append new[:current_length] after cache[:valid_length] along axis.

    Lengths are runtime signed INT8/16/32 scalars or [1] tensors. The caller guarantees nonnegative
    lengths, current_length <= new capacity, and enough destination capacity.
    With write_back=True, cache must be a writable graph input; the native op
    owns mutation. Read-only mode returns old_capacity + new_capacity slots.
    A positive max_attention_length selects native sliding-window behavior;
    output capacity is rounded to 16, independently of the physical cache.
    accepted_count selects native MTP compact-append: valid_length includes
    those accepted tokens from the previous candidates stored in cache.
    The caller guarantees 0 <= accepted_count <= valid_length and a valid
    previous-history/candidate layout; metadata checks cannot verify values.
    The native interpreter currently returns the updated window without
    publishing cache-input mutation; it cannot validate persistent write-back.
    Explicit HMFP8 cache inputs lower through tir.update_kv_cache, retaining
    packed storage and in-place writes. This path supports normal BHSD updates;
    Torch retains floating reference caches. No length bookkeeping is added.
    """

    axis: int = 2
    need_align: bool = True
    write_back: bool = True
    max_attention_length: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.axis) is not int:
            raise TypeError("KVCache axis must be an int")
        if type(self.need_align) is not bool or type(self.write_back) is not bool:
            raise TypeError("KVCache need_align and write_back must be bool")
        if type(self.max_attention_length) is not int or self.max_attention_length < 0:
            raise ValueError("max_attention_length must be a nonnegative integer")
        if type(self.max_attention_length) is not int or self.max_attention_length < 0:
            raise ValueError("max_attention_length must be a nonnegative integer")
        if self.max_attention_length and not self.write_back:
            raise ValueError("read-only KVCache does not support sliding windows")

    @operation(_mlir.lower_kv_cache)
    def __call__(
        self,
        new: Tensor,
        cache: Tensor,
        *,
        valid_length: Tensor,
        current_length: Tensor,
        accepted_count: Tensor | None = None,
    ) -> Tensor: ...
