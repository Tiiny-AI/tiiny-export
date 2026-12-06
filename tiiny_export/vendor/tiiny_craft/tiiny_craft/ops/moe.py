"""Native MoE routing/expert-loop construction with explicit SSFP expert operands."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from ..backends.mlir import moe as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.ssfp import SSFPExpertWeights
from .lut import LUTTable
from .ssfp_linear import SSFPLinear


@dataclass(frozen=True)
class MoeBlock:
    """FP16 [B,T,H] tokens and [B,T,E] routing probabilities, pre-quantized experts.

    Native compiler owns expert outlining and iteration. With topk_outside,
    selected_experts is INT32 [B,T,k]; routing_weights still contains all E
    probabilities. Caller ensures valid unique indices, finite nonnegative
    probabilities and nonzero selected sums when normalization is enabled.
    Positive limit clamps gate above and up on both sides, then adds one to up.
    GELU requires an explicit frontend LUT; SiLU, GELU-tanh and GLU-OSS have defaults.
    Omit parameters.up for an ungated expert. Dynamic pruning is not implemented.
    Optional routing_scale applies per-expert scales after selected-score normalization;
    it requires internal expert selection, and does not affect the chosen expert set.
    """

    hidden_size: int
    intermediate_size: int
    num_experts: int
    k: int
    activation_type: Literal["silu", "gelu", "gelu_tanh", "glu_oss", "relu2"] = "silu"
    normalize_routing_weights: bool = True
    topk_outside: bool = False
    bits: Literal[4, 5, 6, 7, 8] = 4
    limit: float = 0.0
    bfp: str = "none"

    def __post_init__(self) -> None:
        SSFPLinear(self.hidden_size, self.intermediate_size, self.bits)
        SSFPLinear(self.intermediate_size, self.hidden_size, self.bits)
        if type(self.num_experts) is not int or self.num_experts < 1:
            raise ValueError("num_experts must be a positive integer")
        if type(self.k) is not int or not 1 <= self.k <= self.num_experts:
            raise ValueError("k must be an integer in [1,num_experts]")
        if self.activation_type not in ("silu", "gelu", "gelu_tanh", "glu_oss", "relu2"):
            raise ValueError("MoeBlock currently supports silu/gelu/gelu_tanh/glu_oss")
        if isinstance(self.limit, bool) or not math.isfinite(self.limit) or not 0 <= self.limit <= 65504:
            raise ValueError("limit must be finite and in [0,65504]")
        if type(self.normalize_routing_weights) is not bool or type(self.topk_outside) is not bool:
            raise TypeError("routing flags must be bool")
        if self.bfp not in ("none", "g32e8", "g32e8s11"):
            raise ValueError("bfp must be none, g32e8 or g32e8s11")

    @operation(_mlir.lower_moe_block)
    def __call__(
        self,
        hidden_states: Tensor,
        routing_weights: Tensor,
        parameters: SSFPExpertWeights,
        *,
        selected_experts: Tensor | None = None,
        routing_scale: Tensor | None = None,
        activation_table: LUTTable | Tensor | None = None,
    ) -> Tensor: ...


@dataclass(frozen=True)
class MoeBlockOss:
    """GPT-OSS variant using external indices and full-E weights, without normalization.

    Matches source forward's expert-ID indexing: router_indices [B*T,k] and
    routing_weights [B*T,E]. Source normalize_routing_weights is ignored there;
    this API intentionally exposes no normalization switch. All three projections
    are required, and limit must be positive for the native clamp/up-shift path.
    """

    hidden_size: int
    intermediate_size: int
    num_experts: int
    k: int
    activation_type: Literal["silu", "gelu", "gelu_tanh", "glu_oss", "relu2"] = "glu_oss"
    limit: float = 7.0
    bits: Literal[4, 5, 6, 7, 8] = 4
    _operator: MoeBlock = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.limit <= 0:
            raise ValueError("MoeBlockOss requires a positive limit")
        object.__setattr__(
            self,
            "_operator",
            MoeBlock(
                self.hidden_size,
                self.intermediate_size,
                self.num_experts,
                self.k,
                activation_type=self.activation_type,
                normalize_routing_weights=False,
                topk_outside=True,
                bits=self.bits,
                limit=self.limit,
            ),
        )

    @operation(_mlir.lower_moe_block_oss)
    def __call__(
        self,
        hidden_states: Tensor,
        router_indices: Tensor,
        routing_weights: Tensor,
        parameters: SSFPExpertWeights,
        *,
        activation_table: LUTTable | Tensor | None = None,
    ) -> Tensor: ...
