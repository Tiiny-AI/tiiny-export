"""Torch implementations for flash_attention operator declarations."""

from __future__ import annotations

from math import sqrt

import torch

from ...ir.tensor import f16_shape
from ...ops.flash_attention import FlashAttention
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(FlashAttention.__call__)
def execute_flash_attention(
    context: Session,
    self,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    past_seq_length: torch.Tensor | None = None,
    current_input_length: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    requested_p: torch.Tensor | None = None,
) -> torch.Tensor:
    q, k, v = (f16_shape(x) for x in (query, key, value))

    if sink is not None or self.sliding_window:
        raise NotImplementedError("Torch reference FlashAttention does not support sinks or sliding windows")
    if len(q) != 4 or len(k) != 4 or len(v) != 4:
        raise ValueError("FlashAttention requires rank-4 BHSD Q/K/V")
    kv = self.num_heads if self.num_kv_heads is None else self.num_kv_heads
    if q[1] != self.num_heads or k[1] != kv or k[:3] != v[:3] or (q[3] != k[3]):
        raise ValueError("Q/K/V shapes must match declared heads")
    attention_mask = mask
    if bias is not None:
        if (
            self.is_causal or past_seq_length is not None or current_input_length is not None
            or self.sparse_mode is not None or sink is not None
        ):
            raise ValueError("finite bias requires static dense attention without lengths or sinks")
        target = (q[0], q[1], q[2], k[2])
        if bias.ndim != 4 or any(a not in (1, size) for a, size in zip(bias.shape, target)):
            raise ValueError("attention bias must broadcast to [B,Hq,Sq,Sk]")
        if bias.device != query.device or not bias.is_floating_point():
            raise ValueError("attention bias must be floating point on the query device")
        if mask is not None and mask.dtype == torch.bool:
            raise ValueError("finite bias requires a floating visibility mask")
        attention_mask = bias if mask is None else mask + bias
    if self.sparse_mode is not None:
        if (requested_p is None or tuple(requested_p.shape) != (1,)
                or requested_p.dtype not in (torch.float16, torch.float32)):
            raise ValueError("dynamic sparse attention requires FP16/FP32 requested_p[1]")
        if q != k or k != v or q[0] != 1 or not 0 <= self.sparse_prefix_length < q[2]:
            raise ValueError("sparse attention requires identical Q/K/V and a nonempty suffix")
        context.check(torch.isnan(requested_p) | (requested_p >= 1),
                      "Torch sparse reference supports only p=1; use native execution to validate sparse routing")
    elif requested_p is not None:
        raise ValueError("requested_p requires grouped_q_topp attention")
    if key.device != query.device or value.device != query.device:
        raise ValueError("attention operands must be on the same device")
    masked_static = (
        not self.is_causal and mask is not None and (past_seq_length is not None or current_input_length is not None)
    )
    if masked_static:
        for length in (past_seq_length, current_input_length):
            if (
                length is None
                or length.dtype != torch.int32
                or tuple(length.shape) != (1,)
                or length.device != query.device
            ):
                raise ValueError("masked prefix attention requires both past/current INT32 lengths")
        past, current = past_seq_length.reshape(()).long(), current_input_length.reshape(()).long()
        context.check(
            (past >= 0) & (current >= 1) & (current <= q[2]) & (past + current <= k[2]),
            "attention runtime lengths exceed capacity",
        )
        visible = torch.arange(k[2], device=query.device) < past + current
        attention_mask = (
            mask & visible
            if mask.dtype == torch.bool
            else torch.where(visible, mask, torch.full((), -torch.inf, device=query.device, dtype=mask.dtype))
        )
    if self.is_causal:
        for length in (past_seq_length, current_input_length):
            if (
                length is None
                or length.dtype != torch.int32
                or tuple(length.shape) != (1,)
                or (length.device != query.device)
            ):
                raise ValueError("dynamic attention requires both past/current INT32 lengths")
        if query.device.type == "cuda":
            past = past_seq_length.reshape(()).long()
            current = current_input_length.reshape(()).long()
            context.check(
                (past >= 0) & (current >= 1) & (current <= q[2]) & (past + current <= k[2]),
                "attention runtime lengths exceed capacity",
            )
            columns = torch.arange(k[2], device=query.device)[None, :]
            rows = past + torch.arange(q[2], device=query.device)[:, None]
            attention_mask = (columns <= rows) & (columns < past + current)
        else:
            past, current = (int(past_seq_length.item()), int(current_input_length.item()))
            if past < 0 or not 1 <= current <= q[2] or past + current > k[2]:
                raise ValueError("attention runtime lengths exceed capacity")
            key, value = (key[:, :, : past + current], value[:, :, : past + current])
            attention_mask = torch.arange(past + current)[None, :] <= past + torch.arange(q[2])[:, None]
    repeats = self.num_heads // kv
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    scale = 1 / sqrt(q[-1]) if self.scale is None else self.scale
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        is_causal=False,
        scale=scale,
    )
