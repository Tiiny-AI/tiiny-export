"""Drama 3 backbone, Codebook-MTP and streaming codec graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import CraftGraphSpec, default_cpp_v2_build_options, kv_cache_ports

from ..specs import (
    CODEC_CACHE_CAPACITY,
    CODEC_CHUNK_SIZE,
    CODEC_DIM,
    CODEC_ENCODER_CHUNK_SIZE,
    CODEC_HEAD_DIM,
    CODEC_HEADS,
    CODEC_HOP_LENGTH,
    CONVNEXT_HISTORY,
    DAC_ENCODER_CACHE_CAPACITY,
    DAC_FRAMES_PER_CODE,
    NUM_CODEBOOKS,
    QUANTIZER_CACHE_CAPACITY,
)
from .codec import CodecDecoder, CodecEncoder, dac_encoder_state_shapes, dac_state_shapes
from .model import (
    CachePorts,
    Drama3Config,
    Drama3FullLayer,
    Drama3Head,
    Drama3LinearDecodeLayer,
    Drama3LinearLayer,
    Drama3Rope,
    GDNCachePorts,
)
from .mtp import MTPFirstSharedLayer, MTPHead, MTPLayer
from .specs import CodebookMTPConfig
from .weights import ActivationTable, register_constants, register_rope


@dataclass(frozen=True)
class Drama3Precision:
    attention_weights: int
    ffn_weights: int
    head_weights: int
    moe_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> "Drama3Precision":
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
class Drama3Build:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Drama3Graph:
    config: Drama3Config
    sequence_length: int
    context_length: int
    precision: Drama3Precision

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if self.sequence_length not in (1, 256):
            raise ValueError("Drama 3 backbone supports sequence lengths 1 and 256")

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

    def build(self) -> Drama3Build:
        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_constants(self, bindings.registry)
        return Drama3Build(program, bindings.finish())

    def _build_program(self, bindings: nn.ModelBindings) -> tir.Program:
        config = self.config
        s = self.sequence_length
        hidden = self.hidden_spec()
        valid = self.length_spec()
        current = self.length_spec()
        linear_mask = self.mask_spec()

        rope = Drama3Rope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())

        stages: list[tir.Stage] = []
        for index, kind in enumerate(config.layer_types):
            if kind == "linear_attention":
                if s == 1:
                    layer = Drama3LinearDecodeLayer(
                        config,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                        moe_bits=self.precision.moe_weights,
                    )
                else:
                    layer = Drama3LinearLayer(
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
                layer = Drama3FullLayer(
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

        head = Drama3Head(config, bits=self.precision.head_weights)
        head_stage = bindings.bind_model(head)
        builder = tir.GraphBuilder(
            {
                "hidden": hidden,
                "position_ids": self.position_spec(),
                "valid": valid,
                "current": current,
                "linear_mask": linear_mask,
            }
        )
        h, positions, valid_h, current_h, mask_h = builder.inputs
        cos, sin = builder.call(rope_stage, positions, outputs=2)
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
        logits, normed = builder.call(head_stage, h, current_h, outputs=2)
        outputs: dict[str, tir.TensorHandle] = {"logits": logits, "hidden_states": normed}
        outputs.update((f"conv_{index}", value) for index, value in zip(self.linear_indices, conv_outputs, strict=True))
        if s == 1:
            outputs.update(
                (f"state_{index}", value) for index, value in zip(self.linear_indices, state_outputs, strict=True)
            )
        return builder.build(outputs)


@dataclass(frozen=True)
class CodebookMTPGraph:
    """One temporal cache pair per layer. Stage j consumes c[j-1] and predicts c[j]."""

    config: CodebookMTPConfig
    codebook: int
    sequence_length: int
    context_length: int
    precision: Drama3Precision

    def __post_init__(self) -> None:
        if not 1 <= self.codebook <= self.config.residual_layers:
            raise ValueError("invalid residual codebook")
        if self.sequence_length not in (1, 256) or self.sequence_length > self.context_length:
            raise ValueError("Codebook-MTP requires sequence length 1 or 256 within the context")
        if self.context_length % 64 or not 1 <= self.context_length <= self.config.max_position_embeddings:
            raise ValueError("expected a 64-aligned context within the backbone position range")

    @property
    def num_layers(self) -> int:
        return 1 + (self.config.shared_layers if self.codebook == 1 else 0)

    def build(self) -> Drama3Build:
        config, s = self.config, self.sequence_length
        bindings = nn.ModelBindings()
        hidden_spec = tir.TensorSpec((1, s, config.hidden_size))
        inputs = {
            "hidden": hidden_spec,
            "code_ids": tir.TensorSpec((1, s), "int32"),
            "semantic": tir.TensorSpec((1, s, 1)),
            "position_ids": tir.TensorSpec((s,), "int32"),
            "valid": tir.TensorSpec((1,), "int32"),
            "current": tir.TensorSpec((1,), "int32"),
        }
        if self.codebook == 1:
            inputs["unseen"] = hidden_spec
        builder = tir.GraphBuilder(inputs)
        hidden, codes, semantic, positions, valid, current, *extra = builder.inputs
        rope = Drama3Rope(context_length=self.context_length, rotary_dim=config.rotary_dim, sequence_length=s)
        cos, sin = builder.call(tir.stage(rope.as_block()), positions, outputs=2)

        for offset in range(self.num_layers):
            shared = offset < self.num_layers - 1
            first = shared and offset == 0
            index = offset if shared else self.codebook - 1
            layer_type = MTPFirstSharedLayer if first else MTPLayer
            layer = layer_type(config, s, self.context_length, self.precision, shared=shared)
            stage = bindings.bind_model(
                layer,
                prefix="audio_decoder_mtp_shared.layers" if shared else "audio_decoder_mtp.layers",
                indices=(index,),
                layer_ports=kv_cache_ports(
                    (1, config.num_key_value_heads, self.context_length, config.head_dim),
                    cache_hmfp=self.precision.cache_hmfp,
                ),
            )
            hidden = builder.call(
                stage, hidden, codes, semantic, valid, current, cos, sin, *(extra if first else ()), outputs=1
            )

        outputs = {"hidden_states": hidden}
        # Prefill uses known next-frame labels; the output heads are only needed during sampling.
        if s == 1:
            head = bindings.bind_model(
                MTPHead(config, self.precision.head_weights),
                prefix="audio_decoder_mtp.heads",
                indices=(self.codebook - 1,),
            )
            outputs["logits"] = builder.call(head, hidden, outputs=1)
        program = builder.build(outputs)
        register_rope(config, self.context_length, bindings.registry)
        bindings.registry.register_constant(
            "model.activation.sigmoid", shape=(280,), dtype="float16", builder=ActivationTable("sigmoid")
        )
        return Drama3Build(program, bindings.finish())


def _codec_encoder_inputs(chunk_size: int) -> dict[str, tir.TensorSpec]:
    dac_frames = chunk_size * DAC_FRAMES_PER_CODE
    return {
        "pcm": tir.TensorSpec((1, 1, chunk_size * CODEC_HOP_LENGTH)),
        "dac_attention_mask": tir.TensorSpec((1, 1, dac_frames, DAC_ENCODER_CACHE_CAPACITY)),
        "dac_valid": tir.TensorSpec((1,), "int32"),
        "dac_current": tir.TensorSpec((1,), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, chunk_size, QUANTIZER_CACHE_CAPACITY)),
        "valid": tir.TensorSpec((1,), "int32"),
        "current": tir.TensorSpec((1,), "int32"),
        "downsample_cache_0": tir.TensorSpec((1, CODEC_DIM, CONVNEXT_HISTORY)),
        "downsample_cache_1": tir.TensorSpec((1, CODEC_DIM, CONVNEXT_HISTORY)),
        **{f"dac_state_{i}": tir.TensorSpec(shape) for i, shape in enumerate(dac_encoder_state_shapes())},
    }


def _codec_decoder_inputs(chunk_size: int) -> dict[str, tir.TensorSpec]:
    return {
        "codes": tir.TensorSpec((1, NUM_CODEBOOKS, chunk_size), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, chunk_size, CODEC_CACHE_CAPACITY)),
        "valid": tir.TensorSpec((1,), "int32"),
        "current": tir.TensorSpec((1,), "int32"),
        "upsample_cache_0": tir.TensorSpec((1, CODEC_DIM, CONVNEXT_HISTORY)),
        "upsample_cache_1": tir.TensorSpec((1, CODEC_DIM, CONVNEXT_HISTORY)),
        **{f"dac_state_{i}": tir.TensorSpec(shape) for i, shape in enumerate(dac_state_shapes())},
    }


def _codec_attention(
    builder: tir.GraphBuilder,
    bindings: nn.ModelBindings,
    layers: nn.ModuleList,
    prefix: str,
    capacity: int,
    hidden: tir.TensorHandle,
    mask: tir.TensorHandle,
    valid: tir.TensorHandle,
    current: tir.TensorHandle,
) -> tir.TensorHandle:
    # Like S2-Pro, use the native sliding-window cache with explicit absolute frame counters.
    shape = (1, CODEC_HEADS, capacity, CODEC_HEAD_DIM)
    for index, layer in enumerate(layers):
        stage = bindings.bind_model(
            layer, prefix=prefix, indices=(index,), layer_ports=kv_cache_ports(shape, cache_hmfp=False)
        )
        hidden = builder.call(stage, hidden, mask, valid, current, outputs=1)
    return hidden


def _dac_blocks(
    builder: tir.GraphBuilder,
    bindings: nn.ModelBindings,
    dac: nn.Module,
    prefix: str,
    hidden: tir.TensorHandle,
    states: list[tir.TensorHandle],
) -> tuple[tir.TensorHandle, list[tir.TensorHandle]]:
    entry = bindings.bind_model(dac.entry, prefix=f"{prefix}.entry")
    hidden, first = builder.call(entry, hidden, states[0], outputs=2)
    next_states = [first]
    for index, block in enumerate(dac.blocks):
        stage = bindings.bind_model(block, prefix=f"{prefix}.blocks", indices=(index,))
        offset = 1 + 4 * index
        hidden, *updated = builder.call(stage, hidden, *states[offset : offset + 4], outputs=5)
        next_states.extend(updated)
    # The encoder inserts four Transformer layers before the exit convolution.
    return hidden, next_states


def build_codec_encoder_spec(
    *,
    graph_name: str,
    chunk_size: int = CODEC_ENCODER_CHUNK_SIZE,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    model = CodecEncoder(
        chunk_size=chunk_size, attention_bits=attention_bits, ffn_bits=ffn_bits, head_bits=head_bits, act_bits=act_bits
    )
    inputs = _codec_encoder_inputs(chunk_size)
    builder = tir.GraphBuilder(inputs)
    bindings = nn.ModelBindings()
    bind = bindings.bind_model
    pcm, dac_mask, dac_valid, dac_current, mask, valid, current, d0, d1, *states = builder.inputs
    hidden, next_states = _dac_blocks(builder, bindings, model.dac, "encoder", pcm, states)
    hidden = _codec_attention(
        builder,
        bindings,
        model.dac_layers,
        "encoder.block.4.block.5.layers",
        DAC_ENCODER_CACHE_CAPACITY,
        hidden,
        dac_mask,
        dac_valid,
        dac_current,
    )
    hidden, last = builder.call(bind(model.dac.exit, prefix="encoder.exit"), hidden, states[-1], outputs=2)
    hidden, next_d0 = builder.call(bind(model.downsample_0, prefix="quantizer.downsample.0"), hidden, d0, outputs=2)
    hidden, next_d1 = builder.call(bind(model.downsample_1, prefix="quantizer.downsample.1"), hidden, d1, outputs=2)
    hidden = _codec_attention(
        builder,
        bindings,
        model.layers,
        "quantizer.pre_module.layers",
        QUANTIZER_CACHE_CAPACITY,
        hidden,
        mask,
        valid,
        current,
    )
    codes = builder.call(bind(model.rvq, prefix="quantizer"), hidden, outputs=1)
    program = builder.build(
        {
            "codes": codes,
            "next_downsample_cache_0": next_d0,
            "next_downsample_cache_1": next_d1,
            **{f"next_dac_state_{i}": value for i, value in enumerate((*next_states, last))},
        }
    )
    return CraftGraphSpec(
        component="codec_encoder",
        bucket=chunk_size,
        name=graph_name,
        weight_group="codec",
        program=program,
        registry=bindings.finish(),
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=inputs,
        outputs={
            "codes": tir.TensorSpec((1, NUM_CODEBOOKS, chunk_size), "int32"),
            **{
                f"next_{key}": spec
                for key, spec in inputs.items()
                if key.startswith(("downsample_cache_", "dac_state_"))
            },
        },
    )


def build_codec_decoder_spec(
    *,
    graph_name: str,
    chunk_size: int = CODEC_CHUNK_SIZE,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    model = CodecDecoder(
        chunk_size=chunk_size, attention_bits=attention_bits, ffn_bits=ffn_bits, head_bits=head_bits, act_bits=act_bits
    )
    inputs = _codec_decoder_inputs(chunk_size)
    builder = tir.GraphBuilder(inputs)
    bindings = nn.ModelBindings()
    bind = bindings.bind_model
    codes, mask, valid, current, u0, u1, *states = builder.inputs
    hidden = builder.call(bind(model.entry, prefix="quantizer"), codes, outputs=1)
    hidden = _codec_attention(
        builder,
        bindings,
        model.layers,
        "quantizer.post_module.layers",
        CODEC_CACHE_CAPACITY,
        hidden,
        mask,
        valid,
        current,
    )
    hidden, next_u0 = builder.call(bind(model.upsample_0, prefix="quantizer.upsample.0"), hidden, u0, outputs=2)
    hidden, next_u1 = builder.call(bind(model.upsample_1, prefix="quantizer.upsample.1"), hidden, u1, outputs=2)
    hidden, next_states = _dac_blocks(builder, bindings, model.dac, "decoder", hidden, states)
    pcm, last = builder.call(bind(model.dac.exit, prefix="decoder.exit"), hidden, states[-1], outputs=2)
    program = builder.build(
        {
            "pcm": pcm,
            "next_upsample_cache_0": next_u0,
            "next_upsample_cache_1": next_u1,
            **{f"next_dac_state_{i}": value for i, value in enumerate((*next_states, last))},
        }
    )
    return CraftGraphSpec(
        component="codec_decoder",
        bucket=chunk_size,
        name=graph_name,
        weight_group="codec",
        program=program,
        registry=bindings.finish(),
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=inputs,
        outputs={
            "pcm": tir.TensorSpec((1, 1, chunk_size * CODEC_HOP_LENGTH)),
            **{
                f"next_{key}": spec for key, spec in inputs.items() if key.startswith(("upsample_cache_", "dac_state_"))
            },
        },
    )
