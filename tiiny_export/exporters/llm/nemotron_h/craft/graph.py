"""Nemotron-H mixed Mamba2/GQA/MLP schedule and explicit cache geometry."""

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits

from .model import (
    AttentionCachePorts,
    MambaCachePorts,
    NemotronAttentionLayer,
    NemotronHCraftConfig,
    NemotronHead,
    NemotronMambaDecodeLayer,
    NemotronMambaLayer,
    NemotronMLPLayer,
)


@dataclass(frozen=True)
class NemotronHPrecision:
    attention_weights: int = 4
    ffn_weights: int = 4
    head_weights: int = 4

    @classmethod
    def from_quant(cls, *, int8: bool, quant_groups: dict | None) -> "NemotronHPrecision":
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=False)
        return cls(bits["attention"], bits["ffn"], bits["base"])


@dataclass(frozen=True)
class NemotronHBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class NemotronHGraph:
    config: NemotronHCraftConfig
    sequence_length: int
    context_length: int
    precision: NemotronHPrecision = NemotronHPrecision()

    def __post_init__(self) -> None:
        self.config.validate(sequence_lengths=(self.sequence_length,))
        if self.context_length < max(256, self.sequence_length) or self.context_length % 64:
            raise ValueError("Nemotron-H context must be 64-aligned and cover at least 256 tokens and the bucket")
        if self.context_length > self.config.max_position_embeddings:
            raise ValueError("Nemotron-H context exceeds checkpoint capacity")

    def mamba_ports(self) -> MambaCachePorts[tir.TensorSpec]:
        config = self.config
        return MambaCachePorts(
            tir.TensorSpec((1, config.mamba_num_heads * config.padded_head_dim, 4)),
            tir.TensorSpec((1, 2 * config.n_groups * config.ssm_state_size, 4)),
            tir.TensorSpec((1, config.mamba_num_heads, config.ssm_state_size, config.padded_head_dim)),
        )

    def attention_ports(self) -> AttentionCachePorts[tir.TensorSpec]:
        spec = tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.attention_head_dim))
        return AttentionCachePorts(spec, spec)

    def build(self) -> NemotronHBuild:
        config, sequence = self.config, self.sequence_length
        bindings = nn.ModelBindings()
        stages = []
        for index, kind in enumerate(config.hybrid_override_pattern):
            if kind == "M":
                module = NemotronMambaDecodeLayer if sequence == 1 else NemotronMambaLayer
                module = module(config, sequence_length=sequence, bits=self.precision.attention_weights)
                ports = self.mamba_ports()
            elif kind == "*":
                module = NemotronAttentionLayer(config, sequence_length=sequence, bits=self.precision.attention_weights)
                ports = self.attention_ports()
            else:
                module = NemotronMLPLayer(config, bits=self.precision.ffn_weights)
                ports = None
            stages.append(
                bindings.bind_model(
                    module, prefix="backbone.layers", logical_prefix="layers", indices=(index,), layer_ports=ports
                )
            )
        head = bindings.bind_model(NemotronHead(config, bits=self.precision.head_weights))

        builder = tir.GraphBuilder({
            "hidden": tir.TensorSpec((1, sequence, config.hidden_size)),
            "past": tir.TensorSpec((1,), "int32"),
            "current": tir.TensorSpec((1,), "int32"),
            "linear_mask": tir.TensorSpec((1, sequence)),
        })
        h, past, current, linear_mask = builder.inputs
        outputs: dict[str, tir.TensorHandle] = {}
        for index, (kind, stage) in enumerate(zip(config.hybrid_override_pattern, stages, strict=True)):
            if kind == "M":
                if sequence == 1:
                    h, conv_x, conv_bc, state = builder.call(stage, h, linear_mask, current, outputs=4)
                    outputs[f"state_{index}"] = state
                else:
                    h, conv_x, conv_bc = builder.call(stage, h, linear_mask, current, outputs=3)
                outputs[f"conv_x_{index}"] = conv_x
                outputs[f"conv_bc_{index}"] = conv_bc
            elif kind == "*":
                h = builder.call(stage, h, past, current, outputs=1)
            else:
                h = builder.call(stage, h, outputs=1)
        program = builder.build({"logits": builder.call(head, h, current, outputs=1), **outputs})

        return NemotronHBuild(program, bindings.finish())
