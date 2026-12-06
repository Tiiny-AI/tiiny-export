"""One Llama craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import (
    QuantPrecision,
    kv_cache_ports,
    shared_length_ports,
)
from tiiny_export.exporters.llm.llama.craft.model import (
    CachePorts,
    LlamaCraftConfig,
    LlamaModel,
    SharedPorts,
)


@dataclass(frozen=True)
class LlamaPrecision(QuantPrecision):
    @classmethod
    def from_quant(cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = False) -> LlamaPrecision:
        groups = dict(quant_groups or {})
        head = groups.pop("lmhead", None)
        bits = resolve_quant_bits(int8=int8, quant_groups=groups, moe=False)
        head_bits = bits["base"]
        if head is not None:
            schema = head.get("w_schema") if isinstance(head, dict) else None
            if (
                not isinstance(schema, dict)
                or schema.get("fp_mode", "ssfp") != "ssfp"
                or schema.get("bits") not in (4, 8)
            ):
                raise ValueError("quant group 'lmhead' must use a 4/8-bit SSFP w_schema")
            head_bits = int(schema["bits"])
        return cls(
            attention_weights=bits["attention"],
            ffn_weights=bits["ffn"],
            head_weights=head_bits,
            cache_hmfp=cache_hmfp,
        )


@dataclass(frozen=True)
class LlamaGraph:
    """One prefill/decode graph variant: bucket specs, precision, and IR definition."""

    config: LlamaCraftConfig
    sequence_length: int
    context_length: int
    precision: LlamaPrecision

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
    def model(self) -> LlamaModel:
        return LlamaModel(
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
            self.model, self.hidden_spec(), tuple(self.layer_ports() for _ in self.model.layers), self.shared_ports()
        )
