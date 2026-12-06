"""Floating expert routing and projections."""

from __future__ import annotations

from contextlib import ExitStack

import torch
from torch.nn import functional as F

from ...ops.moe import MoeBlock
from ...runtime.dispatch import register
from ...runtime.session import Session
from ...runtime.weights import WeightRef
from ...weights.specs import Weight
from ...weights.ssfp import SSFPExpertWeights


@register(MoeBlock.__call__)
def execute_moe(
    context: Session,
    operator: MoeBlock,
    hidden: torch.Tensor,
    probabilities: torch.Tensor,
    parameters: SSFPExpertWeights,
    selected_experts: torch.Tensor | None = None,
    routing_scale: WeightRef | Weight | torch.Tensor | None = None,
) -> torch.Tensor:
    shape = hidden.shape
    if hidden.ndim != 3 or shape[-1] != operator.hidden_size or (not hidden.is_floating_point()):
        raise ValueError("MoE hidden states must be floating [B,T,H] tensors")
    if tuple(probabilities.shape) != (*shape[:2], operator.num_experts):
        raise ValueError("MoE routing must contain full [B,T,E] probabilities")
    if probabilities.device != hidden.device or not probabilities.is_floating_point():
        raise ValueError("MoE probabilities must be floating tensors on the hidden-state device")
    if operator.topk_outside != (selected_experts is not None):
        raise ValueError("selected_experts must match topk_outside")
    routing = probabilities.reshape(-1, operator.num_experts).float()
    context.check(torch.isfinite(routing) & (routing >= 0), "MoE probabilities must be finite and nonnegative")
    if selected_experts is None:
        scores, indices = routing.topk(operator.k, dim=-1)
    else:
        if (
            selected_experts.shape != (*shape[:2], operator.k)
            or selected_experts.dtype != torch.int32
            or selected_experts.device != hidden.device
        ):
            raise ValueError("MoE selected experts must be INT32 [B,T,k] tensors on the hidden-state device")
        indices = selected_experts.reshape(-1, operator.k).long()
        context.check((indices >= 0) & (indices < operator.num_experts), "MoE expert index out of range")
        indices = indices.clamp(0, operator.num_experts - 1)
        ordered = indices.sort(dim=-1).values
        context.check(ordered[:, 1:] != ordered[:, :-1], "MoE selected experts must be unique")
        scores = routing.gather(-1, indices)
    if operator.normalize_routing_weights:
        total = scores.sum(-1, keepdim=True)
        context.check(total > 0, "MoE selected probability sum must be positive")
        scores = scores / total.clamp_min(torch.finfo(total.dtype).tiny)
    if routing_scale is not None:
        if operator.topk_outside:
            raise ValueError("routing scale requires internal expert selection")
        with context.acquire(routing_scale, hidden.dtype) as scale:
            if scale.shape != (operator.num_experts,):
                raise ValueError("MoE routing scale must have one value per expert")
            scores = scores * scale.float()[indices]
    scores = scores.reshape(-1)
    indices = indices.reshape(-1)
    flat = hidden.reshape(-1, operator.hidden_size)
    routed = hidden.new_empty((indices.numel(), operator.hidden_size))
    with ExitStack() as stack:
        projections = []
        for projection in (parameters.gate, parameters.up, parameters.down):
            if projection is None:
                projections.append(None)
                continue
            reference = projection.mantissa
            weight = stack.enter_context(context.acquire(reference, hidden.dtype, logical=True))
            bias = (
                stack.enter_context(context.acquire(projection.bias, hidden.dtype))
                if projection.bias is not None
                else None
            )
            projections.append((weight, bias))

        def project(
            value: torch.Tensor, indices: torch.Tensor | None, projection: tuple[torch.Tensor, torch.Tensor | None]
        ) -> torch.Tensor:
            weight, bias = projection
            if indices is None:
                result = torch.bmm(value, weight.transpose(-1, -2))
                return result if bias is None else result + bias[:, None, :]
            result = torch.bmm(weight.index_select(0, indices), value.unsqueeze(-1)).squeeze(-1)
            return result if bias is None else result + bias.index_select(0, indices)

        # Large CUDA prefills reuse resident matrices; bound the extra expert activations.
        batched = (
            hidden.device.type == "cuda"
            and flat.shape[0] >= 16
            and indices.numel() >= 4 * operator.num_experts
            and operator.num_experts
            * flat.shape[0]
            * (3 * operator.intermediate_size + operator.hidden_size)
            * hidden.element_size()
            <= 1 << 29
        )
        batches = (
            ((0, indices.numel(), None),)
            if batched
            else (
                (start, min(start + 8, indices.numel()), indices[start : start + 8])
                for start in range(0, indices.numel(), 8)
            )
        )
        for start, end, experts in batches:
            tokens = torch.arange(start, end, device=hidden.device) // operator.k
            value = (
                flat.unsqueeze(0).expand(operator.num_experts, -1, -1)
                if experts is None
                else flat.index_select(0, tokens)
            )
            gate = project(value, experts, projections[0])
            up = project(value, experts, projections[1]) if projections[1] is not None else None
            if operator.limit > 0:
                gate = gate.clamp(max=operator.limit)
                if up is not None:
                    up = up.clamp(-operator.limit, operator.limit) + 1
            if operator.activation_type == "silu":
                gate = F.silu(gate)
            elif operator.activation_type == "glu_oss":
                gate = gate * torch.sigmoid(1.702 * gate)
            else:
                gate = F.gelu(gate, approximate="tanh" if operator.activation_type == "gelu_tanh" else "none")
            value = project(gate * up if up is not None else gate, experts, projections[2])
            if experts is None:
                value = value[indices, tokens]
            routed[start:end].copy_(value * scores[start:end, None])
    routed = routed.reshape(-1, operator.k, operator.hidden_size)
    return routed.sum(dim=1).reshape(shape)
