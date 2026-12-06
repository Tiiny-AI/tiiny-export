"""Torch implementations for kv_cache operator declarations."""

from __future__ import annotations

import torch

from ...ops.kv_cache import KVCache
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(KVCache.__call__)
def execute_kv_cache(
    context: Session,
    self,
    new: torch.Tensor,
    cache: torch.Tensor,
    *,
    valid_length: torch.Tensor,
    current_length: torch.Tensor,
    accepted_count: torch.Tensor | None = None,
) -> torch.Tensor:

    if accepted_count is not None:
        raise NotImplementedError("Torch reference KVCache does not support MTP compaction")
    for length in (valid_length, current_length):
        if length.dtype not in (torch.int8, torch.int16, torch.int32) or length.numel() != 1:
            raise ValueError("KVCache lengths must be signed integer scalars")
    if not -cache.ndim <= self.axis < cache.ndim:
        raise ValueError("KVCache axis is out of range")
    axis = self.axis % cache.ndim
    if new.ndim != cache.ndim or any(
        (a != b for i, (a, b) in enumerate(zip(new.shape, cache.shape, strict=True)) if i != axis)
    ):
        raise ValueError("KVCache shapes must match outside the sequence axis")
    if cache.device != new.device or any((length.device != cache.device for length in (valid_length, current_length))):
        raise ValueError("KVCache operands must be on the same device")
    if cache.dtype != new.dtype or (self.write_back and new.shape[axis] > cache.shape[axis]):
        raise ValueError("KVCache requires matching dtypes and new capacity <= stored capacity")
    if self.max_attention_length and cache.shape[axis] < self.max_attention_length + new.shape[axis] - 1:
        raise ValueError("sliding KVCache capacity must cover window + new capacity - 1")

    if not self.write_back:
        valid, current = valid_length.reshape(()).long(), current_length.reshape(()).long()
        context.check(
            (valid >= 0) & (valid <= cache.shape[axis]) & (current >= 0) & (current <= new.shape[axis]),
            "read-only KVCache runtime lengths exceed capacity",
        )
        positions = torch.arange(cache.shape[axis] + new.shape[axis], device=cache.device)
        shape = [1] * cache.ndim
        shape[axis] = positions.numel()
        old = cache.index_select(axis, positions.clamp(max=cache.shape[axis] - 1))
        tail = new.index_select(axis, (positions - valid).clamp(0, new.shape[axis] - 1))
        return torch.where(
            (positions < valid).reshape(shape), old,
            torch.where((positions < valid + current).reshape(shape), tail, torch.zeros_like(tail)),
        )

    def output() -> torch.Tensor:
        if not self.max_attention_length:
            return cache
        length = (self.max_attention_length + new.shape[axis] - 1 + 15) // 16 * 16
        past = valid_length.reshape(()).long()
        count = past.clamp(max=self.max_attention_length - 1)
        positions = torch.arange(length, device=cache.device)
        indices = (past - count + positions).clamp(0, cache.shape[axis] - 1)
        mask_shape = [1] * cache.ndim
        mask_shape[axis] = length
        visible = positions < count + current_length.reshape(())
        value = cache.index_select(axis, indices)
        return torch.where(visible.reshape(mask_shape), value, torch.zeros_like(value))

    if cache.device.type == "cuda":
        valid, current = (valid_length.reshape(()).long(), current_length.reshape(()).long())
        context.check(
            (valid >= 0) & (current >= 0) & (current <= new.shape[axis]) & (valid + current <= cache.shape[axis]),
            "KVCache runtime lengths exceed capacity",
        )
        positions = torch.arange(new.shape[axis], device=cache.device)
        destinations = (valid + positions).remainder(cache.shape[axis])
        mask_shape = [1] * cache.ndim
        mask_shape[axis] = new.shape[axis]
        updates = torch.where((positions < current).reshape(mask_shape), new, cache.index_select(axis, destinations))
        cache.index_copy_(axis, destinations, updates)
        return output()
    valid, current = (int(valid_length.item()), int(current_length.item()))
    if valid < 0 or not 0 <= current <= new.shape[axis] or valid + current > cache.shape[axis]:
        raise ValueError("KVCache runtime lengths exceed capacity")
    cache.narrow(axis, valid, current).copy_(new.narrow(axis, 0, current))
    return output()
