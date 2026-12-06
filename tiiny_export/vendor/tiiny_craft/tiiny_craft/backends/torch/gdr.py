"""Floating Gated Delta Rule scans with explicit persistent state semantics."""

import torch

from ...ops.gdr import GDRChunkScan, GDRRecurrentScan
from ...ops.tri_inverse import GDRBlockTriInverse
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef


@register(GDRRecurrentScan.__call__)
def execute_recurrent_scan(
    context: Session,
    operator: GDRRecurrentScan,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> torch.Tensor:
    if key.ndim != 4 or query.shape != key.shape or key.shape[2] != 1 or value.shape[:3] != key.shape[:3]:
        raise ValueError("GDR query/key must match [B,H,1,Dk], value must be [B,H,1,Dv]")
    if g.shape != key.shape[:3] or beta.shape != key.shape[:3]:
        raise ValueError("GDR g and beta must be [B,H,1]")
    if initial_state.shape != (*key.shape[:2], key.shape[-1], value.shape[-1]):
        raise ValueError("GDR initial_state must be [B,H,Dk,Dv]")
    state = initial_state.float() * g.float().exp()[..., None]
    residual = (value.float() - key.float() @ state) * beta.float()[..., None]
    return (state + key.float().transpose(-1, -2) @ residual).to(initial_state.dtype)


@register(GDRChunkScan.__call__)
def execute_chunk_scan(
    context: Session,
    operator: GDRChunkScan,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cumdecay: torch.Tensor,
    decay_mask: torch.Tensor,
    mask_incl: WeightRef | torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
) -> torch.Tensor:
    if isinstance(mask_incl, WeightRef):
        with context.acquire(mask_incl, query.dtype) as mask:
            return execute_chunk_scan(
                context, operator, query, key, value, k_cumdecay, decay_mask, mask, g, initial_state
            )
    prefix = (query.shape[0], operator.num_heads, operator.num_chunks, operator.chunk_size)
    expected = (
        (*prefix, operator.k_head_dim),
        (*prefix, operator.k_head_dim),
        (*prefix, operator.v_head_dim),
        (*prefix, operator.k_head_dim),
        (*prefix, operator.chunk_size),
        (operator.chunk_size, operator.chunk_size),
        prefix,
        (prefix[0], operator.num_heads, operator.k_head_dim, operator.v_head_dim),
    )
    values = (query, key, value, k_cumdecay, decay_mask, mask_incl, g, initial_state)
    if any(tuple(tensor.shape) != shape for tensor, shape in zip(values, expected, strict=True)):
        raise ValueError("GDR chunk input shapes must match the declared chunk/head geometry")
    q, k, v, kc, decay, mask, gate = (tensor.float() for tensor in values[:-1])
    state = initial_state.float().clone()
    outputs = []
    for chunk in range(operator.num_chunks):
        qi, ki, vi, gi = q[:, :, chunk], k[:, :, chunk], v[:, :, chunk], gate[:, :, chunk]
        updated = vi - kc[:, :, chunk] @ state
        attention = (qi @ ki.transpose(-1, -2)) * decay[:, :, chunk] * mask
        outputs.append((qi * gi.exp()[..., None]) @ state + attention @ updated)
        state = (
            state * gi[..., -1, None, None].exp()
            + (ki * (gi[..., -1, None] - gi).exp()[..., None]).transpose(-1, -2) @ updated
        )
    initial_state.copy_(state.to(initial_state.dtype))
    return torch.stack(outputs, dim=2).to(value.dtype)


@register(GDRBlockTriInverse.__call__)
def execute_tri_inverse(
    context: Session, operator: GDRBlockTriInverse, attn: torch.Tensor, eye_b_batched: WeightRef | torch.Tensor
) -> torch.Tensor:
    size, block = operator.chunk_size, operator.block_size
    if attn.ndim != 5 or attn.shape[-2:] != (size, size):
        raise ValueError("attn must have shape [B,H,N,chunk_size,chunk_size]")
    count = size // block
    with context.acquire(eye_b_batched, torch.float32) as eye:
        if eye.numel() != attn.shape[0] * attn.shape[1] * attn.shape[2] * count * block * block:
            raise ValueError("eye_b_batched size must match the diagonal blocks")
        identity = eye.reshape(*attn.shape[:3], count, block, block)[..., 0, :, :]
        matrix = attn.float()
        result = torch.zeros_like(matrix)
        for start in range(0, size, block):
            diagonal = matrix[..., start : start + block, start : start + block]
            power = identity.clone()
            inverse = identity.clone()
            for _ in range(1, 2**operator.neumann_series_length_exp):
                power = power @ diagonal
                inverse = inverse + power
            result[..., start : start + block, start : start + block] = inverse
            if start:
                result[..., start : start + block, :start] = inverse @ (
                    matrix[..., start : start + block, :start] @ result[..., :start, :start]
                )
    return result.to(attn.dtype)
