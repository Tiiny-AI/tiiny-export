"""One Qwen3-MoE craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_craft import define
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import kv_cache_ports, shared_length_ports
from tiiny_export.exporters.llm.qwen3_moe.craft.model import (
    CachePorts,
    Qwen3MoeCraftConfig,
    Qwen3MoeModel,
    SharedPorts,
)


@dataclass(frozen=True)
class Qwen3MoePrecision:
    attention_weights: int
    moe_weights: int
    head_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = False

    def __post_init__(self) -> None:
        for name in ("attention_weights", "moe_weights", "head_weights"):
            if getattr(self, name) not in (4, 8):
                raise ValueError(f"{name} must be 4 or 8")
        if self.attention_qkvp not in (8, 16):
            raise ValueError("attention_qkvp must be 8 or 16")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be bool")

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = False
    ) -> Qwen3MoePrecision:
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=True)
        return cls(
            attention_weights=bits["attention"],
            moe_weights=bits["moe"],
            head_weights=bits["base"],
            cache_hmfp=cache_hmfp,
        )


@dataclass(frozen=True)
class Qwen3MoeGraph:
    """One prefill/decode graph variant: bucket specs, precision, and IR definition."""

    config: Qwen3MoeCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3MoePrecision

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def layer_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def shared_ports(self) -> SharedPorts[tir.TensorSpec]:
        return shared_length_ports()

    def weight_registry(self):
        return self.definition.weight_registry

    def build_program(self) -> tir.Program:
        return self.definition.program

    @cached_property
    def model(self) -> Qwen3MoeModel:
        return Qwen3MoeModel(
            self.config,
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            attention_bits=self.precision.attention_weights,
            moe_bits=self.precision.moe_weights,
            head_bits=self.precision.head_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
        )

    @cached_property
    def definition(self):
        return define(
            self.model, self.hidden_spec(), tuple(self.layer_ports() for _ in self.model.layers), self.shared_ports()
        )
