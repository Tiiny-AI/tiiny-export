"""Qwen4-MoE craft prefill & decode graph builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import kv_cache_ports
from tiiny_export.exporters.llm.qwen4_moe.craft.model import (
    CachePorts,
    GDNCachePorts,
    Qwen4MoeCraftConfig,
    Qwen4MoeFullLayer,
    Qwen4MoeHead,
    Qwen4MoeLinearDecodeLayer,
    Qwen4MoeLinearLayer,
    Qwen4MoeLinearPLEDecodeLayer,
    Qwen4MoeLinearPLELayer,
    Qwen4MoeRope,
    Qwen4MoeShortlistHead,
    Qwen4MoeStreamExpand,
)


@dataclass(frozen=True)
class Qwen4MoePrecision:
    attention_weights: int
    ffn_weights: int
    head_weights: int
    moe_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> "Qwen4MoePrecision":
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
class Qwen4MoeBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Qwen4MoeGraph:
    config: Qwen4MoeCraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen4MoePrecision
    shortlist: bool = False

    def __post_init__(self) -> None:
        if self.shortlist and self.sequence_length != 1:
            raise ValueError("Shortlist output requires one-token decode")
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if self.sequence_length != 1 and (self.sequence_length < 64 or self.sequence_length % 64):
            raise ValueError("Qwen4-MoE graph supports decode=1 and prefill multiples of 64")

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.config.layer_types) if kind == "linear_attention")

    @property
    def full_indices(self) -> tuple[int, ...]:
        return tuple(
            i for i, kind in enumerate(self.config.layer_types) if kind in ("full_attention", "indexed_attention")
        )

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def ple_embedding_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.ple_embed_dim))

    def ple_conv_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.hc_hidden_size, self.config.ple_conv_state_len))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def position_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((self.sequence_length,), "int32")

    def mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length), "float16")

    def full_cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def linear_cache_specs(self) -> GDNCachePorts[tir.TensorSpec]:
        c = self.config
        conv_dim = 2 * c.linear_num_key_heads * c.linear_key_head_dim
        conv_dim += c.linear_num_value_heads * c.linear_value_head_dim
        return GDNCachePorts(
            tir.TensorSpec((1, conv_dim, c.linear_conv_kernel_dim)),
            tir.TensorSpec((1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim)),
        )

    def full_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.full_cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def build(self) -> Qwen4MoeBuild:
        from tiiny_export.exporters.llm.qwen4_moe.craft.weights import register_constants

        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_constants(self, bindings.registry)
        return Qwen4MoeBuild(program, bindings.finish())

    def _build_program(self, bindings: nn.ModelBindings) -> tir.Program:
        config = self.config
        s = self.sequence_length
        ple_idx = config.ple_layer_idx
        layer_prefix = f"{config.checkpoint_prefix}.layers"

        expand_stage = tir.stage(Qwen4MoeStreamExpand(config.hc_count).as_block())
        rope = Qwen4MoeRope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())

        stages: list[tir.Stage] = []
        for index, kind in enumerate(config.layer_types):
            if kind == "linear_attention":
                is_ple = index == ple_idx
                if s == 1:
                    layer_cls = Qwen4MoeLinearPLEDecodeLayer if is_ple else Qwen4MoeLinearDecodeLayer
                    layer = layer_cls(
                        config,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                        moe_bits=self.precision.moe_weights,
                    )
                else:
                    layer_cls = Qwen4MoeLinearPLELayer if is_ple else Qwen4MoeLinearLayer
                    layer = layer_cls(
                        config,
                        sequence_length=s,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                        moe_bits=self.precision.moe_weights,
                    )
                stage = bindings.bind_model(
                    layer,
                    prefix=layer_prefix,
                    indices=(index,),
                    layer_ports=self.linear_cache_specs(),
                )
            else:
                layer = Qwen4MoeFullLayer(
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
                    prefix=layer_prefix,
                    indices=(index,),
                    layer_ports=self.full_ports(),
                )
            stages.append(stage)

        head = (Qwen4MoeShortlistHead if self.shortlist else Qwen4MoeHead)(
            config,
            bits=self.precision.head_weights,
            hc_bits=self.precision.attention_weights,
        )
        head_stage = bindings.bind_model(head, prefix=config.checkpoint_prefix)

        graph_inputs: dict[str, tir.TensorSpec] = {
            "hidden": self.hidden_spec(),
            "time_position_ids": self.position_spec(),
            "height_position_ids": self.position_spec(),
            "width_position_ids": self.position_spec(),
            "valid": self.length_spec(),
            "current": self.length_spec(),
            "linear_mask": self.mask_spec(),
        }
        if ple_idx is not None:
            graph_inputs["ple_embedding"] = self.ple_embedding_spec()
            graph_inputs["ple_conv_in"] = self.ple_conv_spec()

        builder = tir.GraphBuilder(graph_inputs)
        if ple_idx is not None:
            h_in, t_ids, h_ids, w_ids, valid_h, current_h, mask_h, ple_emb_h, ple_conv_in_h = builder.inputs
        else:
            h_in, t_ids, h_ids, w_ids, valid_h, current_h, mask_h = builder.inputs
            ple_emb_h = ple_conv_in_h = None

        hyper = builder.call(expand_stage, h_in, outputs=1)
        cos, sin = builder.call(rope_stage, t_ids, h_ids, w_ids, outputs=2)

        conv_outputs: list[tir.TensorHandle] = []
        state_outputs: list[tir.TensorHandle] = []
        ple_conv_out_h: tir.TensorHandle | None = None

        for index, (kind, stage) in enumerate(zip(config.layer_types, stages, strict=True)):
            if kind == "linear_attention":
                if index == ple_idx:
                    if s == 1:
                        hyper, conv, state, ple_conv_out_h = builder.call(
                            stage, hyper, ple_emb_h, ple_conv_in_h, mask_h, current_h, outputs=4
                        )
                        state_outputs.append(state)
                    else:
                        hyper, conv, ple_conv_out_h = builder.call(
                            stage, hyper, ple_emb_h, ple_conv_in_h, mask_h, current_h, outputs=3
                        )
                else:
                    if s == 1:
                        hyper, conv, state = builder.call(stage, hyper, mask_h, current_h, outputs=3)
                        state_outputs.append(state)
                    else:
                        hyper, conv = builder.call(stage, hyper, mask_h, current_h, outputs=2)
                conv_outputs.append(conv)
            else:
                hyper = builder.call(stage, hyper, valid_h, current_h, cos, sin, outputs=1)

        short: dict[str, tir.TensorHandle] = {}
        if self.shortlist:
            logits, short["short_scores"], short["short_ids"] = builder.call(head_stage, hyper, current_h, outputs=3)
        else:
            logits = builder.call(head_stage, hyper, current_h, outputs=1)
        outputs: dict[str, tir.TensorHandle] = {"logits": logits}
        if ple_conv_out_h is not None:
            outputs["ple_conv_out"] = ple_conv_out_h
        outputs.update((f"conv_{index}", value) for index, value in zip(self.linear_indices, conv_outputs, strict=True))
        if s == 1:
            outputs.update(
                (f"state_{index}", value) for index, value in zip(self.linear_indices, state_outputs, strict=True)
            )
        outputs.update(short)
        return builder.build(outputs)
