"""Torch reference kernels for scheduled static and grouped-Q top-p attention."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from ...ops.static_attention import _grouped_q_top_p_attention, _static_attention
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_static_attention)
def execute_static_attention(
    context: Session,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    *,
    valid_kv_length: torch.Tensor | None = None,
    valid_q_length: torch.Tensor | None = None,
    tiles: tuple[int, int] = (512, 1024),
    prescaled: bool = True,
    head_tile: int | None = None,
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
) -> torch.Tensor:
    del context, tiles, head_tile
    kv_count = key.shape[2] if valid_kv_length is None else int(valid_kv_length.item())
    scale = 1.0 if prescaled else None
    if valid_q_length is None:
        return functional.scaled_dot_product_attention(
            query,
            key[:, :, :kv_count],
            value[:, :, :kv_count],
            attn_mask=mask[..., :kv_count],
            scale=scale,
            enable_gqa=query.shape[1] != key.shape[1],
        )
    q_count = int(valid_q_length.item())
    attn_mask = mask[..., :kv_count]
    if attn_mask.ndim >= 2 and attn_mask.shape[-2] != 1:
        attn_mask = attn_mask[..., :q_count, :]
    result = functional.scaled_dot_product_attention(
        query[:, :, :q_count],
        key[:, :, :kv_count],
        value[:, :, :kv_count],
        attn_mask=attn_mask,
        scale=scale,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    out_heads = query.shape[1] if heads is None else heads
    out_capacity = query.shape[2] if capacity is None else capacity
    out_width = query.shape[3] if width is None else width
    output = torch.zeros(
        (query.shape[0], out_heads, out_capacity, out_width),
        dtype=result.dtype,
        device=result.device,
    )
    output[:, :, :q_count] = result
    return output


@register(_grouped_q_top_p_attention)
def execute_grouped_q_top_p_attention(
    context: Session,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    active_length: torch.Tensor,
    requested_p: torch.Tensor,
    *,
    prefix_length: int,
    tiles: tuple[int, int] = (512, 512),
    q_mean: torch.Tensor | None = None,
    k_mean: torch.Tensor | None = None,
    scores: torch.Tensor | None = None,
    head_tile: int | None = None,
    valid_prefix_kv_length: torch.Tensor | None = None,
    valid_prefix_q_length: torch.Tensor | None = None,
) -> torch.Tensor:
    del tiles, q_mean, k_mean, scores, head_tile
    context.check(
        torch.isnan(requested_p) | (requested_p >= 1),
        "Torch grouped-Q reference supports only dense p=1; validate sparse routing with native execution",
    )
    if valid_prefix_kv_length is not None:
        kv_count = int(valid_prefix_kv_length.item())
        if not 0 <= kv_count <= prefix_length:
            raise ValueError("valid_prefix_kv_length exceeds prefix capacity")
        mask = mask.clone()
        mask[..., kv_count:prefix_length] = torch.finfo(mask.dtype).min
    output = execute_static_attention(
        context,
        query,
        key,
        value,
        mask,
        valid_kv_length=active_length,
        valid_q_length=active_length,
    )
    if valid_prefix_q_length is not None:
        q_count = int(valid_prefix_q_length.item())
        if not 0 <= q_count <= prefix_length:
            raise ValueError("valid_prefix_q_length exceeds prefix capacity")
        output[:, :, q_count:prefix_length] = 0
    return output
