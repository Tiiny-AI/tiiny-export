"""One Nemotron 3 Embedding craft graph: precision configuration and IR definition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.exporters.common.craft import QuantPrecision

from .model import Nemotron3EmbeddingCraftConfig, Nemotron3EmbeddingModel


Nemotron3EmbeddingPrecision = QuantPrecision


@dataclass(frozen=True)
class Nemotron3EmbeddingGraph:
    """One bidirectional sequence-length bucket: specs, precision, and IR definition."""

    config: Nemotron3EmbeddingCraftConfig
    sequence_length: int
    precision: Nemotron3EmbeddingPrecision

    def __post_init__(self) -> None:
        if self.sequence_length < 64 or self.sequence_length % 64:
            raise ValueError("require sequence_length to be a positive multiple of 64")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def attention_mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, 1, self.sequence_length, self.sequence_length))

    def pooling_mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length))

    def build_program(self) -> tir.Program:
        return self.definition.program

    def weight_registry(self):
        return self.definition.weight_registry

    @cached_property
    def model(self) -> Nemotron3EmbeddingModel:
        return Nemotron3EmbeddingModel(
            self.config,
            sequence_length=self.sequence_length,
            attention_bits=self.precision.attention_weights,
            ffn_bits=self.precision.ffn_weights,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        return define(
            self.model,
            self.hidden_spec(),
            self.attention_mask_spec(),
            self.pooling_mask_spec(),
        )
