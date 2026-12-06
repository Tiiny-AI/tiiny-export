"""One Qwen3 craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.exporters.common.craft import (
    QuantPrecision,
    kv_cache_ports,
    shared_length_ports,
)
from tiiny_export.exporters.llm.qwen3.craft.model import (
    CachePorts,
    Qwen3CraftConfig,
    Qwen3Model,
    SharedPorts,
)


Qwen3Precision = QuantPrecision


@dataclass(frozen=True)
class Qwen3Graph:
    """One prefill/decode graph variant: bucket specs, precision, and IR definition."""

    config: Qwen3CraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3Precision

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

    def build_program(self) -> tir.Program:
        return self.definition.program

    def weight_registry(self):
        return self.definition.weight_registry

    @cached_property
    def model(self) -> Qwen3Model:
        return Qwen3Model(
            self.config,
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
            head_bits=self.precision.head_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        return define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports() for _ in self.model.layers),
            self.shared_ports(),
        )
