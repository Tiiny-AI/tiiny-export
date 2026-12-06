"""Nine-input Qwen3-VL Embedding native graph built through @craft.program DAG definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import QuantPrecision, kv_cache_ports

from .model import CachePorts, Qwen3VLEmbeddingCraftConfig, Qwen3VLEmbeddingModel


@dataclass(frozen=True)
class Qwen3VLEmbeddingPrecision(QuantPrecision):
    cache_hmfp: bool = True

    @classmethod
    def from_quant(cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True):
        return super().from_quant(int8=int8, quant_groups=quant_groups, moe=False, cache_hmfp=cache_hmfp)


@dataclass(frozen=True)
class Qwen3VLEmbeddingBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Qwen3VLEmbeddingGraph:
    config: Qwen3VLEmbeddingCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3VLEmbeddingPrecision

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def ports_spec(self) -> CachePorts[tir.TensorSpec | tir.CacheSpec]:
        shape = (1, self.config.num_key_value_heads, self.context_length, self.config.head_dim)
        return kv_cache_ports(shape, cache_hmfp=self.precision.cache_hmfp)

    @cached_property
    def model(self) -> Qwen3VLEmbeddingModel:
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))
        return Qwen3VLEmbeddingModel(
            self.config,
            context_length=self.context_length,
            sequence_length=self.sequence_length,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
            qkvp_bits=self.precision.attention_qkvp,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        hidden = self.hidden_spec()
        position = tir.TensorSpec((self.sequence_length,), "int32")
        length = tir.TensorSpec((1,), "int32")
        caches = tuple(self.ports_spec() for _ in self.model.layers)
        return define(
            self.model,
            hidden,
            position,
            position,
            position,
            length,
            length,
            hidden,
            hidden,
            hidden,
            caches,
        )

    def build(self) -> Qwen3VLEmbeddingBuild:
        return Qwen3VLEmbeddingBuild(self.definition.program, self.definition.weight_registry)

    def build_program(self) -> tir.Program:
        return self.definition.program
