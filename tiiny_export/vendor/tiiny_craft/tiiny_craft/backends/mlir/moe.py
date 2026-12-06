"""MLIR implementations for moe operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, reshape, shape_of
from ...ops._lut import _moe_gelu_tanh_table, _moe_glu_oss_table, _moe_relu2_table, _moe_silu_table
from ...ops.constant import constant
from ...ops.lut import LUTTable
from ...weights.ssfp import SSFPExpertWeights, pack_ssfp_projection


def lower_moe_block(
    self,
    hidden_states: ir.Value,
    routing_weights: ir.Value,
    parameters: SSFPExpertWeights,
    *,
    selected_experts: ir.Value | None = None,
    routing_scale: ir.Value | None = None,
    activation_table: LUTTable | ir.Value | None = None,
) -> ir.Value:

    shape = f16_shape(hidden_states)
    if len(shape) != 3 or shape[-1] != self.hidden_size:
        raise ValueError("hidden_states must have shape [B,T,hidden_size]")
    if f16_shape(routing_weights) != (*shape[:2], self.num_experts):
        raise ValueError("routing_weights must contain full [B,T,num_experts] probabilities")
    if self.topk_outside != (selected_experts is not None):
        raise ValueError("selected_experts must be supplied exactly when topk_outside=True")
    if selected_experts is not None:
        if shape_of(selected_experts) != (
            *shape[:2],
            self.k,
        ) or selected_experts.type.element_type != ir.IntegerType.get_signed(32):
            raise ValueError("selected_experts must be INT32 [B,T,k]")
    if routing_scale is not None:
        from ...ops.binary import div, mul
        from ...ops.reduction import Reduce
        from ...ops.topk import TopK

        if self.topk_outside or f16_shape(routing_scale) != (self.num_experts,):
            raise ValueError("routing scale requires internal expert selection and one value per expert")
        values, selected_experts = TopK(self.k)(routing_weights)
        if self.normalize_routing_weights:
            routing_weights = div(routing_weights, Reduce("sum", -1, keepdim=True)(values))
        routing_weights = mul(routing_weights, routing_scale)
    if activation_table is None and self.activation_type == "silu":
        activation_table = _moe_silu_table()
    elif activation_table is None and self.activation_type == "gelu_tanh":
        activation_table = _moe_gelu_tanh_table()
    elif activation_table is None and self.activation_type == "glu_oss":
        activation_table = _moe_glu_oss_table()
    elif activation_table is None and self.activation_type == "relu2":
        activation_table = _moe_relu2_table()
    if activation_table is None:
        raise ValueError(
            f"{self.activation_type} MoE requires an explicit activation_table from offline frontend preparation"
        )
    if isinstance(activation_table, LUTTable):
        activation_table = activation_table.packed()
    if f16_shape(activation_table) != (280,):
        raise ValueError("activation_table must be FP16 [280]")
    # The compiler's default expert template derives Co from a 32-byte
    # physical lane axis. Low-bit packing must happen after that template.
    gate = pack_ssfp_projection(
        parameters.gate,
        self.hidden_size,
        self.intermediate_size,
        self.bits,
        experts=self.num_experts,
        pack_low_bits=False,
    )
    down = pack_ssfp_projection(
        parameters.down,
        self.intermediate_size,
        self.hidden_size,
        self.bits,
        experts=self.num_experts,
        pack_low_bits=False,
    )
    up = (
        pack_ssfp_projection(
            parameters.up,
            self.hidden_size,
            self.intermediate_size,
            self.bits,
            experts=self.num_experts,
            pack_low_bits=False,
        )
        if parameters.up is not None
        else None
    )
    moe_op = xh2.MoeBlockOp(
        output=hidden_states.type,
        input=hidden_states,
        router_probs=routing_weights,
        gate_experts_weight=gate.mantissa,
        gate_experts_bias=gate.bias
        if gate.bias is not None
        else constant(np.zeros((self.num_experts, self.intermediate_size), np.float16)),
        gate_experts_weight_exp=gate.exponent,
        gate_experts_weight_scale=gate.scale,
        up_experts_weight=up.mantissa if up is not None else None,
        up_experts_bias=(
            up.bias
            if up.bias is not None
            else constant(np.zeros((self.num_experts, self.intermediate_size), np.float16))
        )
        if up is not None
        else None,
        up_experts_weight_exp=up.exponent if up is not None else None,
        up_experts_weight_scale=up.scale if up is not None else None,
        down_experts_weight=down.mantissa,
        down_experts_bias=down.bias
        if down.bias is not None
        else constant(np.zeros((self.num_experts, self.hidden_size), np.float16)),
        down_experts_weight_exp=down.exponent,
        down_experts_weight_scale=down.scale,
        lut_table=activation_table,
        bfp=ir.Attribute.parse(f"#hmcc<bfp {self.bfp}>"),
        k=self.k,
        moe_block_type=ir.Attribute.parse("#xh2<moe_type gptoss>" if self.limit > 0 else "#xh2<moe_type normal>"),
        up_gate_clamp_limit=self.limit,
        up_shift=1.0 if self.limit > 0 else 0.0,
        topk_index=selected_experts,
        topk_outside=self.topk_outside or routing_scale is not None,
        normalize_routing_weights=self.normalize_routing_weights and routing_scale is None,
        moe_hmfp_act_bits=8,
        saturate=True,
        num_block_region=0,
    )
    tokens = shape[0] * shape[1]
    unique_experts = min(self.k, self.num_experts) if tokens == 1 else self.num_experts
    total_routes = unique_experts if tokens == 1 else tokens * min(self.k, self.num_experts)
    i64 = ir.IntegerType.get_signless(64)
    moe_op.operation.attributes["moe_activated_experts"] = ir.DictAttr.get(
        {
            "unique_experts": ir.IntegerAttr.get(i64, unique_experts),
            "num_experts": ir.IntegerAttr.get(i64, self.num_experts),
            "total_routes": ir.IntegerAttr.get(i64, total_routes),
            "num_tokens": ir.IntegerAttr.get(i64, tokens),
        }
    )
    return moe_op.result


def lower_moe_block_oss(
    self,
    hidden_states: ir.Value,
    router_indices: ir.Value,
    routing_weights: ir.Value,
    parameters: SSFPExpertWeights,
    *,
    activation_table: LUTTable | ir.Value | None = None,
) -> ir.Value:
    shape = f16_shape(hidden_states)
    if len(shape) != 3 or shape[-1] != self.hidden_size:
        raise ValueError("hidden_states must have shape [B,T,hidden_size]")
    tokens = shape[0] * shape[1]
    if shape_of(router_indices) != (tokens, self.k):
        raise ValueError("router_indices must have shape [B*T,k]")
    if f16_shape(routing_weights) != (tokens, self.num_experts):
        raise ValueError("routing_weights must contain full [B*T,num_experts] probabilities")
    return self._operator(
        hidden_states,
        reshape(routing_weights, (*shape[:2], self.num_experts)),
        parameters,
        selected_experts=reshape(router_indices, (*shape[:2], self.k)),
        activation_table=activation_table,
    )
