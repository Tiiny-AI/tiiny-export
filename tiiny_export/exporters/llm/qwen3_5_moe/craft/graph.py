"""Qwen3.5-MoE craft prefill graph: 3 linear + 1 full per group."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import kv_cache_ports
from tiiny_export.exporters.llm.qwen3_5_moe.craft.model import (
    CachePorts,
    GDNCachePorts,
    Qwen35MoeCraftConfig,
    Qwen35MoeFullLayer,
    Qwen35MoeHead,
    Qwen35MoeLinearDecodeLayer,
    Qwen35MoeLinearLayer,
    Qwen35MoeRope,
)


@dataclass(frozen=True)
class Qwen35MoePrecision:
    attention_weights: int
    ffn_weights: int
    head_weights: int
    moe_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> "Qwen35MoePrecision":
        groups = dict(quant_groups or {})
        unknown = groups.keys() - {"attention", "ffn", "mlp", "moe"}
        if unknown:
            raise ValueError(f"unsupported quant group(s) {sorted(unknown)}")
        bits = resolve_quant_bits(
            int8=int8,
            quant_groups={key: value for key, value in groups.items() if key != "moe"},
            moe=False,
        )
        sparse = resolve_quant_bits(
            int8=int8,
            quant_groups={key: value for key, value in groups.items() if key in ("attention", "moe")},
            moe=True,
        )
        return cls(
            attention_weights=bits["attention"],
            ffn_weights=bits["ffn"],
            head_weights=bits["base"],
            moe_weights=sparse["moe"],
            cache_hmfp=cache_hmfp,
        )

    def to_manifest(self) -> dict[str, Any]:
        return {
            "attention_weights": self.attention_weights,
            "ffn_weights": self.ffn_weights,
            "head_weights": self.head_weights,
            "moe_weights": self.moe_weights,
            "attention_qkvp": self.attention_qkvp,
            "cache_hmfp": self.cache_hmfp,
        }


@dataclass(frozen=True)
class Qwen35MoeBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Qwen35MoeGraph:
    config: Qwen35MoeCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen35MoePrecision

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if self.sequence_length not in (1, 256):
            raise ValueError("Qwen3.5-MoE graph supports sequence lengths 1 and 256")

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.config.layer_types) if kind == "linear_attention")

    @property
    def full_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.config.layer_types) if kind == "full_attention")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def position_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((self.sequence_length,), "int32")

    def mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length), "float16")

    def full_cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def linear_cache_specs(self) -> GDNCachePorts[tir.TensorSpec]:
        config = self.config
        conv_dim = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        return GDNCachePorts(
            tir.TensorSpec((1, conv_dim, config.linear_conv_kernel_dim)),
            tir.TensorSpec(
                (
                    1,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                )
            ),
        )

    def full_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.full_cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def logits_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, 1, self.config.vocab_size))

    def weight_registry(self):
        return self.build().registry

    def constant_catalog(self):
        return self.weight_registry().catalog()

    def build_program(self) -> tir.Program:
        return self.build().program

    def build(self) -> Qwen35MoeBuild:
        from tiiny_export.exporters.llm.qwen3_5_moe.craft.weights import register_constants

        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_constants(self, bindings.registry)
        return Qwen35MoeBuild(program, bindings.finish())

    def _build_program(self, bindings: nn.ModelBindings) -> tir.Program:
        config = self.config
        s = self.sequence_length
        hidden = self.hidden_spec()
        valid = self.length_spec()
        current = self.length_spec()
        time_ids = self.position_spec()
        height_ids = self.position_spec()
        width_ids = self.position_spec()
        linear_mask = self.mask_spec()

        rope = Qwen35MoeRope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())

        stages: list[tir.Stage] = []
        for index, kind in enumerate(config.layer_types):
            if kind == "linear_attention":
                if s == 1:
                    layer = Qwen35MoeLinearDecodeLayer(
                        config,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                        moe_bits=self.precision.moe_weights,
                    )
                else:
                    layer = Qwen35MoeLinearLayer(
                        config,
                        sequence_length=s,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                        moe_bits=self.precision.moe_weights,
                    )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.linear_cache_specs(),
                )
            else:
                layer = Qwen35MoeFullLayer(
                    config,
                    sequence_length=s,
                    context_length=self.context_length,
                    bits=self.precision.attention_weights,
                    ffn_bits=self.precision.ffn_weights,
                    moe_bits=self.precision.moe_weights,
                    qkvp_bits=self.precision.attention_qkvp,
                )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.full_ports(),
                )
            stages.append(stage)

        head = Qwen35MoeHead(config, bits=self.precision.head_weights)
        head_stage = bindings.bind_model(head)
        builder = tir.GraphBuilder({
            "hidden": hidden,
            "time_position_ids": time_ids,
            "height_position_ids": height_ids,
            "width_position_ids": width_ids,
            "valid": valid,
            "current": current,
            "linear_mask": linear_mask,
        })
        h, t_ids, h_ids, w_ids, valid_h, current_h, mask_h = builder.inputs
        cos, sin = builder.call(rope_stage, t_ids, h_ids, w_ids, outputs=2)
        conv_outputs: list[tir.TensorHandle] = []
        state_outputs: list[tir.TensorHandle] = []
        for kind, stage in zip(config.layer_types, stages, strict=True):
            if kind == "linear_attention":
                if s == 1:
                    h, conv, state = builder.call(stage, h, mask_h, current_h, outputs=3)
                    state_outputs.append(state)
                else:
                    h, conv = builder.call(stage, h, mask_h, current_h, outputs=2)
                conv_outputs.append(conv)
            else:
                h = builder.call(stage, h, valid_h, current_h, cos, sin, outputs=1)
        logits = builder.call(head_stage, h, current_h, outputs=1)
        outputs: dict[str, tir.TensorHandle] = {"logits": logits}
        outputs.update(
            (f"conv_{index}", value) for index, value in zip(self.linear_indices, conv_outputs, strict=True)
        )
        if s == 1:
            outputs.update(
                (f"state_{index}", value) for index, value in zip(self.linear_indices, state_outputs, strict=True)
            )
        return builder.build(outputs)
