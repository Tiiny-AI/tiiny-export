"""Floating Mamba2 SSD kernels with explicit output and state ownership."""

import torch

from ...ops.mamba import Mamba2ChunkScan, Mamba2RecurrentScan
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(Mamba2RecurrentScan.__call__)
def execute_recurrent_scan(
    context: Session,
    operator: Mamba2RecurrentScan,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if key.ndim != 4 or query.shape != key.shape or key.shape[2] != 1 or value.shape[:3] != key.shape[:3]:
        raise ValueError("Mamba2 query/key must match [B,H,1,Dk], value must be [B,H,1,Dv]")
    if g.shape != key.shape[:3] or state.shape != (*key.shape[:2], key.shape[-1], value.shape[-1]):
        raise ValueError("Mamba2 g must be [B,H,1] and state must be [B,H,Dk,Dv]")
    updated = state.float() * g.float().exp()[..., None] + key.float().transpose(-1, -2) * value.float()
    output = (updated * query.float().transpose(-1, -2)).sum(dim=-2, keepdim=True)
    return output.to(value.dtype), updated.to(state.dtype)


@register(Mamba2ChunkScan.__call__)
def execute_chunk_scan(
    context: Session,
    operator: Mamba2ChunkScan,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay_mask: torch.Tensor,
    mask_incl: torch.Tensor,
    g_cumsum: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    prefix = (query.shape[0], operator.num_heads, operator.num_chunks, operator.chunk_size)
    expected = (
        (*prefix, operator.k_head_dim),
        (*prefix, operator.k_head_dim),
        (*prefix, operator.v_head_dim),
        (*prefix, operator.chunk_size),
        (operator.chunk_size, operator.chunk_size),
        prefix,
        (prefix[0], operator.num_heads, operator.k_head_dim, operator.v_head_dim),
    )
    values = (query, key, value, decay_mask, mask_incl, g_cumsum, state)
    if any(tuple(tensor.shape) != shape for tensor, shape in zip(values, expected, strict=True)):
        raise ValueError("Mamba2 chunk input shapes must match the declared chunk/head geometry")
    q, k, v, decay, mask, gate = (tensor.float() for tensor in values[:-1])
    running = state.float().clone()
    outputs = []
    for chunk in range(operator.num_chunks):
        qi, ki, vi, gi = q[:, :, chunk], k[:, :, chunk], v[:, :, chunk], gate[:, :, chunk]
        attention = (qi @ ki.transpose(-1, -2)) * decay[:, :, chunk] * mask
        outputs.append((qi * gi.exp()[..., None]) @ running + attention @ vi)
        running = (
            running * gi[..., -1, None, None].exp()
            + (ki * (gi[..., -1, None] - gi).exp()[..., None]).transpose(-1, -2) @ vi
        )
    state.copy_(running.to(state.dtype))
    return torch.stack(outputs, dim=2).to(value.dtype)
