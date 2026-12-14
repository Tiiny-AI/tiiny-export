"""Gemma4-E five-input schedule with PLE and explicit internal KV sharing."""

from dataclasses import asdict, dataclass
from functools import cached_property

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_export.core.quantization import resolve_quant_bits

from .model import (
    CachePorts,
    Gemma4EConsumer,
    Gemma4ECraftConfig,
    Gemma4EFullConsumer,
    Gemma4EFullProducer,
    Gemma4EFullPublisher,
    Gemma4EHead,
    Gemma4EPLE,
    Gemma4EPLESelect,
    Gemma4EProducer,
    Gemma4EPublisher,
)


@dataclass(frozen=True)
class Gemma4EPrecision:
    attention_weights: int = 4
    ffn_weights: int = 4
    head_weights: int = 4
    cache_hmfp: bool = True

    @classmethod
    def from_quant(cls, *, int8, quant_groups, cache_hmfp=True):
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=False)
        return cls(bits["attention"], bits["ffn"], bits["base"], cache_hmfp)

    def __post_init__(self):
        if any(bits not in (4, 8) for bits in (self.attention_weights, self.ffn_weights, self.head_weights)):
            raise ValueError("weight bits must be 4/8")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be bool")

    def to_manifest(self):
        return asdict(self)


@dataclass(frozen=True)
class Gemma4EGraph:
    config: Gemma4ECraftConfig
    sequence_length: int
    context_length: int
    precision: Gemma4EPrecision

    def __post_init__(self):
        self.config.validate(context_length=self.context_length, sequence_lengths=(self.sequence_length,))
        if self.sequence_length != 1 and self.sequence_length % 64:
            raise ValueError("Gemma4-E prefill must be a multiple of 64; decode is 1")

    def layer_ports(self, index):
        if index >= self.config.first_shared_layer:
            raise ValueError("shared layers have no persistent KV ports")
        layer = self.config.layers[index]
        shape = (1, layer.num_key_value_heads, self.context_length, layer.head_dim)
        publishes = self.config.kv_source_layers.get(layer.kind) == index
        if self.precision.cache_hmfp and layer.kind == "full_attention" and not publishes:
            # Publishing layers keep FP16 K/V so cross-stage dataflow avoids encoded outputs without decode.axis.
            return CachePorts(tir.CacheSpec(shape, role="k"), tir.CacheSpec(shape, role="v"))
        return CachePorts(tir.TensorSpec(shape), tir.TensorSpec(shape))

    @cached_property
    def built(self):
        bindings = nn.ModelBindings()
        config, seq = self.config, self.sequence_length
        ple_stage = bindings.bind_model(
            Gemma4EPLE(config, sequence_length=seq, bits=self.precision.ffn_weights),
            prefix=config.checkpoint_prefix,
            logical_prefix="ple",
        )
        selectors = [
            bindings.bind_component(Gemma4EPLESelect(i, seq, config.hidden_size_per_layer_input))
            for i in range(config.num_hidden_layers)
        ]
        stages = []
        sources = config.kv_source_layers
        for index, layer in enumerate(config.layers):
            shared = index >= config.first_shared_layer
            publishes = not shared and sources.get(layer.kind) == index
            if layer.kind == "full_attention":
                cls = Gemma4EFullConsumer if shared else Gemma4EFullPublisher if publishes else Gemma4EFullProducer
            else:
                cls = Gemma4EConsumer if shared else Gemma4EPublisher if publishes else Gemma4EProducer
            model = cls(
                config,
                layer,
                shared=shared,
                sequence_length=seq,
                context_length=self.context_length,
                precision=self.precision,
            )
            stages.append(
                bindings.bind_model(
                    model,
                    prefix=f"{config.checkpoint_prefix}.layers",
                    logical_prefix="layers",
                    indices=(index,),
                    layer_ports=None if shared else self.layer_ports(index),
                )
            )
        head = bindings.bind_model(Gemma4EHead(config, bits=self.precision.head_weights))
        mask_width = (config.sliding_window + seq - 1 + 15) // 16 * 16
        builder = tir.GraphBuilder({
            "hidden": tir.TensorSpec((1, seq, config.hidden_size)),
            "valid": tir.TensorSpec((1,), "int32"),
            "current": tir.TensorSpec((1,), "int32"),
            "attention_mask": tir.TensorSpec((1, 1, seq, mask_width)),
            "per_layer_embeddings": tir.TensorSpec(
                (1, seq, config.num_hidden_layers, config.hidden_size_per_layer_input)
            ),
        })
        hidden, valid, current, attention_mask, per_layer_embeddings = builder.inputs
        ple = builder.call(ple_stage, hidden, per_layer_embeddings, outputs=1)
        published: dict[str, tuple[tir.TensorHandle, tir.TensorHandle]] = {}
        for index, (layer, stage, select) in enumerate(zip(config.layers, stages, selectors, strict=True)):
            layer_ple = builder.call(select, ple, outputs=1)
            if layer.kind == "full_attention":
                if index >= config.first_shared_layer:
                    key, value = published[layer.kind]
                    hidden = builder.call(stage, hidden, layer_ple, key, value, valid, outputs=1)
                elif sources.get(layer.kind) == index:
                    hidden, key, value = builder.call(stage, hidden, layer_ple, valid, current, outputs=3)
                    published[layer.kind] = (key, value)
                else:
                    hidden = builder.call(stage, hidden, layer_ple, valid, current, outputs=1)
            elif index >= config.first_shared_layer:
                key, value = published[layer.kind]
                hidden = builder.call(stage, hidden, layer_ple, key, value, valid, attention_mask, outputs=1)
            elif sources.get(layer.kind) == index:
                hidden, key, value = builder.call(stage, hidden, layer_ple, valid, current, attention_mask, outputs=3)
                published[layer.kind] = (key, value)
            else:
                hidden = builder.call(stage, hidden, layer_ple, valid, current, attention_mask, outputs=1)
        program = builder.build({"logits": builder.call(head, hidden, current, outputs=1)})

        return program, bindings.finish()

    def build_program(self):
        return self.built[0]

    def weight_registry(self):
        return self.built[1]
