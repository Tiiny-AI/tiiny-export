"""Logical expert parameters; backend layouts are generated beside Linear's layouts."""

from typing import Literal

import tiiny_ir as tir

from ..ops.moe import MoeBlock
from ..types import Tensor
from ..weights.ssfp import SSFPExpertWeights, SSFPLinearWeights
from .module import Module
from .parameters import OperandLayout, Parameter


class _ExpertProjection(Module):
    def __init__(self, inputs: int, outputs: int, experts: int, *, bits: int, bias: bool) -> None:
        self.weight = Parameter((experts, outputs, inputs))
        self.bias = Parameter((experts, outputs)) if bias else None
        self._parameter_layouts = {
            self.weight: OperandLayout(
                "ssfp_experts",
                (("bits", bits),),
                (
                    ("mantissa", tir.TensorSpec((experts, inputs // 64, 64, outputs), "int8")),
                    ("scale", tir.TensorSpec((experts, inputs // 64, 1, outputs))),
                ),
            )
        }

    def operands(self) -> SSFPLinearWeights:
        mantissa, scale = self.weight.value()
        return SSFPLinearWeights(mantissa, scale, self.bias.value() if self.bias is not None else None)


class MoE(Module):
    """Own gate/up/down logical expert projections, with an optional gate.

    Models declare checkpoint bindings on ``gate.weight``, ``up.weight`` and
    ``down.weight`` (and biases). SSFP operands belong to the backend only.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        k: int,
        *,
        gated: bool = True,
        bias: bool = False,
        bits: Literal[4, 5, 6, 7, 8] = 4,
        activation_type: Literal["silu", "gelu", "gelu_tanh", "glu_oss", "relu2"] = "silu",
        normalize_routing_weights: bool = True,
        topk_outside: bool = False,
        limit: float = 0.0,
        bfp: str = "none",
        expert_scale: bool = False,
    ) -> None:
        if any(type(flag) is not bool for flag in (gated, bias, expert_scale)):
            raise TypeError("MoE gated, bias and expert_scale must be bool")
        if expert_scale and topk_outside:
            raise ValueError("expert_scale currently requires internal expert selection")
        if not gated and limit > 0:
            raise ValueError("MoE clamp/up-shift requires a gate projection")
        self._operator = MoeBlock(
            hidden_size,
            intermediate_size,
            num_experts,
            k,
            activation_type=activation_type,
            normalize_routing_weights=normalize_routing_weights,
            topk_outside=topk_outside,
            bits=bits,
            limit=limit,
            bfp=bfp,
        )
        self.gate = (
            _ExpertProjection(hidden_size, intermediate_size, num_experts, bits=bits, bias=bias) if gated else None
        )
        self.up = _ExpertProjection(hidden_size, intermediate_size, num_experts, bits=bits, bias=bias)
        self.down = _ExpertProjection(intermediate_size, hidden_size, num_experts, bits=bits, bias=bias)
        self.scale = Parameter((num_experts,)) if expert_scale else None

    def forward(
        self, hidden: Tensor, probabilities: Tensor, *, selected_experts: Tensor | None = None
    ) -> Tensor:
        parameters = SSFPExpertWeights(
            self.gate.operands() if self.gate is not None else self.up.operands(),
            self.down.operands(),
            self.up.operands() if self.gate is not None else None,
        )
        return self._operator(
            hidden,
            probabilities,
            parameters,
            selected_experts=selected_experts,
            routing_scale=self.scale.value() if self.scale is not None else None,
        )
