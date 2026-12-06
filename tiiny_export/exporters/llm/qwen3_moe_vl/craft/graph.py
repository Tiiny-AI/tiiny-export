"""Nine-input Qwen3-MoE-VL native graph with ordinary static layer traversal."""

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import kv_cache_ports

from .model import (
    Qwen3MoEVLCraftConfig,
    Qwen3MoEVLDecoderLayer,
    Qwen3MoEVLDeepStack,
    Qwen3MoEVLHead,
    Qwen3MoEVLRope,
)


@dataclass(frozen=True)
class Qwen3MoEVLPrecision:
    attention_weights: int
    moe_weights: int
    head_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    def __post_init__(self) -> None:
        if any(getattr(self, name) not in (4, 8) for name in ("attention_weights", "moe_weights", "head_weights")):
            raise ValueError("weight precision must be 4 or 8 bits")
        if self.attention_qkvp not in (8, 16) or type(self.cache_hmfp) is not bool:
            raise ValueError("invalid attention or cache precision")

    @classmethod
    def from_quant(cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True):
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=True)
        return cls(bits["attention"], bits["moe"], bits["base"], cache_hmfp=cache_hmfp)


@dataclass(frozen=True)
class Qwen3MoEVLBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Qwen3MoEVLGraph:
    config: Qwen3MoEVLCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen3MoEVLPrecision

    def hidden_spec(self):
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def ports_spec(self):
        shape = (1, self.config.num_key_value_heads, self.context_length, self.config.head_dim)
        return kv_cache_ports(shape, cache_hmfp=self.precision.cache_hmfp)

    def build(self) -> Qwen3MoEVLBuild:
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))
        bindings = nn.ModelBindings()
        rope = bindings.bind_component(
            Qwen3MoEVLRope(self.config, context_length=self.context_length, sequence_length=self.sequence_length)
        )

        def _make_layer():
            return Qwen3MoEVLDecoderLayer(
                self.config,
                sequence_length=self.sequence_length,
                attention_bits=self.precision.attention_weights,
                ffn_bits=self.precision.moe_weights,
                qkvp_bits=self.precision.attention_qkvp,
            )

        prefix_count = min(3, self.config.num_hidden_layers)
        prefix_stages = tuple(
            bindings.bind_model(
                _make_layer(),
                prefix="model.language_model.layers",
                logical_prefix="layers",
                indices=(index,),
                layer_ports=self.ports_spec(),
            )
            for index in range(prefix_count)
        )
        tail_count = self.config.num_hidden_layers - prefix_count
        tail_stage = (
            bindings.bind_model(
                _make_layer(),
                prefix="model.language_model.layers",
                logical_prefix="layers",
                indices=range(prefix_count, self.config.num_hidden_layers),
                layer_ports=self.ports_spec(),
            )
            if tail_count > 0
            else None
        )
        deepstack = tir.stage(Qwen3MoEVLDeepStack().as_block())
        head = bindings.bind_model(Qwen3MoEVLHead(self.config, bits=self.precision.head_weights))
        hidden = self.hidden_spec()
        position = tir.TensorSpec((self.sequence_length,), "int32")
        length = tir.TensorSpec((1,), "int32")

        builder = tir.GraphBuilder({
            "inputs_embeds": hidden,
            "time_position_ids": position,
            "height_position_ids": position,
            "width_position_ids": position,
            "past_seq_length": length,
            "current_input_length": length,
            "deepstack_image_embeds_0": hidden,
            "deepstack_image_embeds_1": hidden,
            "deepstack_image_embeds_2": hidden,
        })
        (
            h,
            time_position_ids,
            height_position_ids,
            width_position_ids,
            past_seq_length,
            current_input_length,
            ds0,
            ds1,
            ds2,
        ) = builder.inputs
        cos, sin = builder.call(rope, time_position_ids, height_position_ids, width_position_ids, outputs=2)
        visual = (ds0, ds1, ds2)
        for index, layer in enumerate(prefix_stages):
            h = builder.call(layer, h, past_seq_length, current_input_length, cos, sin, outputs=1)
            h = builder.call(deepstack, h, visual[index], outputs=1)
        if tail_stage is not None:
            if tail_count > 1:
                with builder.loop(tail_count):
                    h = builder.call(tail_stage, h, past_seq_length, current_input_length, cos, sin, outputs=(h,))
            else:
                h = builder.call(tail_stage, h, past_seq_length, current_input_length, cos, sin, outputs=1)
        logits = builder.call(head, h, current_input_length, outputs=1)
        return Qwen3MoEVLBuild(builder.build({"logits": logits}), bindings.finish())

    def build_program(self) -> tir.Program:
        return self.build().program
