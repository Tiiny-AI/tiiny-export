"""Gemma4 four-input graph ABI and heterogeneous cache declarations."""

from dataclasses import asdict, dataclass
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import define
from tiiny_export.core.quantization import resolve_quant_bits

from .model import CachePorts, Gemma4CraftConfig, Gemma4Model, SharedPorts


@dataclass(frozen=True)
class Gemma4Precision:
    attention_weights: int = 4
    ffn_weights: int = 4
    moe_weights: int = 4
    head_weights: int = 4
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    @classmethod
    def from_quant(cls, *, int8, quant_groups, cache_hmfp=True):
        groups = quant_groups or {}
        if unknown := set(groups) - {"attention", "ffn", "moe"}:
            raise ValueError(f"unsupported Gemma4 quant groups: {sorted(unknown)}")
        dense = resolve_quant_bits(int8=int8, quant_groups={k: v for k, v in groups.items() if k != "moe"}, moe=False)
        sparse = resolve_quant_bits(int8=int8, quant_groups={k: v for k, v in groups.items() if k != "ffn"}, moe=True)
        return cls(dense["attention"], dense["ffn"], sparse["moe"], dense["base"], cache_hmfp=cache_hmfp)

    def __post_init__(self):
        if any(
            bits not in (4, 8)
            for bits in (self.attention_weights, self.ffn_weights, self.moe_weights, self.head_weights)
        ):
            raise ValueError("weight bits must be 4/8")
        if self.attention_qkvp not in (8, 16) or type(self.cache_hmfp) is not bool:
            raise ValueError("attention_qkvp must be 8/16 and cache_hmfp bool")

    def to_manifest(self):
        return asdict(self)


@dataclass(frozen=True)
class Gemma4Graph:
    config: Gemma4CraftConfig
    sequence_length: int
    context_length: int
    precision: Gemma4Precision

    def __post_init__(self):
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))

    def hidden_spec(self):
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def layer_ports(self, index):
        layer = self.config.layers[index]
        shape = (1, layer.num_key_value_heads, self.context_length, layer.head_dim)
        if self.precision.cache_hmfp and layer.kind == "full_attention":
            return CachePorts(tir.CacheSpec(shape, role="k"), tir.CacheSpec(shape, role="v"))
        return CachePorts(tir.TensorSpec(shape), tir.TensorSpec(shape))

    def shared_ports(self):
        length = (self.config.sliding_window + self.sequence_length - 1 + 15) // 16 * 16
        return SharedPorts(
            tir.TensorSpec((1,), "int32"),
            tir.TensorSpec((1,), "int32"),
            tir.TensorSpec((1, 1, self.sequence_length, length)),
        )

    @cached_property
    def model(self):
        return Gemma4Model(
            self.config,
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            precision=self.precision,
        )

    @cached_property
    def definition(self):
        return define(
            self.model,
            self.hidden_spec(),
            tuple(self.layer_ports(i) for i in range(self.config.num_hidden_layers)),
            self.shared_ports(),
        )

    def weight_registry(self):
        return self.definition.weight_registry

    def build_program(self):
        return self.definition.program
