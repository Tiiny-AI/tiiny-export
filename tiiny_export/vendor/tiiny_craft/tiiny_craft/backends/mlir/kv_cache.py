"""MLIR implementations for kv_cache operator declarations."""

from __future__ import annotations

import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape


def _length(value: ir.Value) -> ir.Value:
    if not isinstance(value.type, ir.RankedTensorType):
        raise ValueError("KVCache lengths must be ranked signed integer tensors")
    tensor = value.type
    if (
        tuple(tensor.shape) not in ((), (1,))
        or tensor.encoding is not None
        or tensor.element_type not in tuple(ir.IntegerType.get_signed(bits) for bits in (8, 16, 32))
    ):
        raise ValueError("KVCache lengths must be INT8/16/32 scalars or tensors of shape [1]")
    if tensor.rank == 0:
        return hmir.ReshapeOp(ir.RankedTensorType.get((1,), tensor.element_type), value, (1,)).result
    return value


def lower_kv_cache(
    self,
    new: ir.Value,
    cache: ir.Value,
    *,
    valid_length: ir.Value,
    current_length: ir.Value,
    accepted_count: ir.Value | None = None,
) -> ir.Value:

    incoming = f16_shape(new)
    packed = (
        isinstance(cache.type, ir.RankedTensorType)
        and cache.type.element_type == ir.IntegerType.get_signed(8)
        and cache.type.encoding == ir.Attribute.parse("#hmcc<ti pack=g32e8>")
    )
    if packed:
        if (
            self.axis not in (2, -2) or not self.write_back or not self.need_align
            or self.max_attention_length or accepted_count is not None
        ):
            raise ValueError("HMFP8 KVCache requires BHSD axis 2 and normal in-place write-back")
        return tir.update_kv_cache(
            cache, new, old_length=_length(valid_length), new_length=_length(current_length)
        )
    stored = f16_shape(cache)
    rank = len(stored)
    if rank < 2 or len(incoming) != rank or not -rank <= self.axis < rank:
        raise ValueError("KVCache requires equal ranks >= 2 and a valid sequence axis")
    axis = self.axis % rank
    if any(a != b for i, (a, b) in enumerate(zip(incoming, stored, strict=True)) if i != axis):
        raise ValueError("KVCache shapes must match outside the sequence axis")
    valid_length, current_length = _length(valid_length), _length(current_length)
    window = self.max_attention_length
    mode = xh2.KvCacheUpdateMode.Normal
    if accepted_count is not None:
        if not self.write_back or not window or incoming[axis] <= 1:
            raise ValueError("accepted_count requires sliding-window write-back and new capacity > 1")
        accepted_count = _length(accepted_count)
        mode = xh2.KvCacheUpdateMode.SlidingWindowMtpCompactAppend
    output_shape = list(stored)
    if self.write_back:
        if incoming[axis] > stored[axis]:
            raise ValueError("KVCache new capacity must not exceed writable cache capacity")
        if window:
            required = window + incoming[axis] - 1
            if stored[axis] < required:
                raise ValueError("sliding KVCache capacity must be >= window + new capacity - 1")
            output_shape[axis] = ((required + 15) // 16) * 16
    else:
        if rank != 4 or axis != 2:
            raise ValueError("read-only KVCache requires rank-4 BHSD tensors and axis 2")
        output_shape[axis] += incoming[axis]
    output = ir.RankedTensorType.get(output_shape, cache.type.element_type)
    op = xh2.KvCacheOp(
        output,
        new,
        current_length,
        cache,
        valid_length,
        axis,
        need_align=self.need_align,
        write_back=self.write_back,
        max_attention_length=window,
        accepted_count=accepted_count,
        kv_cache_update_mode=mode,
    )
    return op.result
