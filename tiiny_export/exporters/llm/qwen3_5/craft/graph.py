"""Qwen3.5 craft graphs: hybrid 3-linear + 1-full decoder (prefill/verify/decode) and MTP draft head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.quantization import resolve_quant_bits, resolve_weight_groups
from tiiny_export.exporters.common.craft import QuantPrecision, kv_cache_ports
from tiiny_export.exporters.llm.qwen3_5.craft.model import (
    CachePorts,
    GDNCachePorts,
    Qwen35CraftConfig,
    Qwen35FullLayer,
    Qwen35GDNCommitLayer,
    Qwen35GDNUnpack,
    Qwen35Head,
    Qwen35LinearDecodeLayer,
    Qwen35LinearLayer,
    Qwen35LinearVerifyLayer,
    Qwen35MTPDecodeHead,
    Qwen35MTPFullHead,
    Qwen35MTPFusion,
    Qwen35MTPNormHead,
    Qwen35MTPPrefillHead,
    Qwen35Rope,
    make_gdn_pack_block,
)


@dataclass(frozen=True)
class Qwen35Precision(QuantPrecision):
    cache_hmfp: bool = True
    mtp_weights: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mtp_weights is not None and self.mtp_weights not in (4, 5, 6, 7, 8):
            raise ValueError("mtp_weights must be in 4..8 or None")

    @property
    def mtp_attention_weights(self) -> int:
        return self.attention_weights if self.mtp_weights is None else self.mtp_weights

    @property
    def mtp_ffn_weights(self) -> int:
        return self.ffn_weights if self.mtp_weights is None else self.mtp_weights

    @classmethod
    def from_quant(
        cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True
    ) -> "Qwen35Precision":
        groups = dict(quant_groups or {})
        mtp_override = resolve_weight_groups(
            {"mtp": groups.pop("mtp")} if "mtp" in groups else None,
            allowed=("mtp",),
        ).get("mtp")
        bits = resolve_quant_bits(int8=int8, quant_groups=groups or None, moe=False)
        return cls(
            attention_weights=bits["attention"],
            ffn_weights=bits["ffn"],
            head_weights=bits["base"],
            cache_hmfp=cache_hmfp,
            mtp_weights=mtp_override,
        )

    def to_manifest(self) -> dict[str, Any]:
        data = super().to_manifest()
        if data.get("mtp_weights") is None:
            data.pop("mtp_weights", None)
        return data


@dataclass(frozen=True)
class Qwen35Build:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class Qwen35Graph:
    config: Qwen35CraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen35Precision
    return_hidden: bool = False

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if self.sequence_length not in (1, 256) and not (self.return_hidden and 1 < self.sequence_length < 64):
            raise ValueError("Qwen3.5 graph supports sequence lengths 1, 256, or MTP verify lengths 2..63")

    @property
    def is_verify(self) -> bool:
        return 1 < self.sequence_length < 64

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
        out_len = self.sequence_length if self.is_verify else 1
        return tir.TensorSpec((1, out_len, self.config.vocab_size))

    def weight_registry(self):
        return self.build().registry

    def constant_catalog(self):
        return self.weight_registry().catalog()

    def build_program(self) -> tir.Program:
        return self.build().program

    def build(self) -> Qwen35Build:
        from tiiny_export.exporters.llm.qwen3_5.craft.weights import register_constants

        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_constants(self, bindings.registry)
        return Qwen35Build(program, bindings.finish())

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

        rope = Qwen35Rope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())

        stages: list[tir.Stage] = []
        for index, kind in enumerate(config.layer_types):
            if kind == "linear_attention":
                if s == 1:
                    layer = Qwen35LinearDecodeLayer(
                        config,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                    )
                elif self.is_verify:
                    layer = Qwen35LinearVerifyLayer(
                        config,
                        sequence_length=s,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                    )
                else:
                    layer = Qwen35LinearLayer(
                        config,
                        sequence_length=s,
                        bits=self.precision.attention_weights,
                        ffn_bits=self.precision.ffn_weights,
                    )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.linear_cache_specs(),
                )
            else:
                layer = Qwen35FullLayer(
                    config,
                    sequence_length=s,
                    context_length=self.context_length,
                    bits=self.precision.attention_weights,
                    ffn_bits=self.precision.ffn_weights,
                    qkvp_bits=self.precision.attention_qkvp,
                )
                stage = bindings.bind_model(
                    layer,
                    prefix="model.language_model.layers",
                    indices=(index,),
                    layer_ports=self.full_ports(),
                )
            stages.append(stage)

        if self.return_hidden:
            head: nn.Model = (
                Qwen35MTPPrefillHead(config, bits=self.precision.head_weights)
                if s >= 64
                else Qwen35MTPFullHead(config, bits=self.precision.head_weights)
            )
        else:
            head = Qwen35Head(config, bits=self.precision.head_weights)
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
        verify_conv_bufs: list[tir.TensorHandle] = []
        verify_kw_bufs: list[tir.TensorHandle] = []
        verify_da_bufs: list[tir.TensorHandle] = []
        for kind, stage in zip(config.layer_types, stages, strict=True):
            if kind == "linear_attention":
                if s == 1:
                    h, conv, state = builder.call(stage, h, mask_h, current_h, outputs=3)
                    conv_outputs.append(conv)
                    state_outputs.append(state)
                elif self.is_verify:
                    h, conv_buf, kw_buf, da_buf = builder.call(stage, h, mask_h, outputs=4)
                    verify_conv_bufs.append(conv_buf)
                    verify_kw_bufs.append(kw_buf)
                    verify_da_bufs.append(da_buf)
                else:
                    h, conv = builder.call(stage, h, mask_h, current_h, outputs=2)
                    conv_outputs.append(conv)
            else:
                h = builder.call(stage, h, valid_h, current_h, cos, sin, outputs=1)

        outputs: dict[str, tir.TensorHandle] = {}
        if self.return_hidden:
            if s >= 64:
                logits, hidden_out = builder.call(head_stage, h, current_h, outputs=2)
            else:
                logits, hidden_out = builder.call(head_stage, h, outputs=2)
            outputs["logits"] = logits
            outputs["hidden_states"] = hidden_out
        else:
            outputs["logits"] = builder.call(head_stage, h, current_h, outputs=1)

        if self.is_verify:
            num_linear = len(verify_conv_bufs)
            if num_linear == 1:
                outputs["gdn_conv"] = verify_conv_bufs[0]
                outputs["gdn_kw"] = verify_kw_bufs[0]
                outputs["gdn_da"] = verify_da_bufs[0]
            else:
                pack_block = make_gdn_pack_block(num_linear)
                outputs["gdn_conv"] = builder.call(tir.stage(pack_block), *verify_conv_bufs, outputs=1)
                outputs["gdn_kw"] = builder.call(tir.stage(pack_block), *verify_kw_bufs, outputs=1)
                outputs["gdn_da"] = builder.call(tir.stage(pack_block), *verify_da_bufs, outputs=1)
        else:
            for index, value in zip(self.linear_indices, conv_outputs, strict=True):
                outputs[f"conv_{index}"] = value
            if s == 1:
                for index, value in zip(self.linear_indices, state_outputs, strict=True):
                    outputs[f"state_{index}"] = value
        return builder.build(outputs)


@dataclass(frozen=True)
class Qwen35MTPGraph:
    """Single-layer Qwen3.5 MTP draft/prefill/catchup graph sharing target lm_head weights."""

    config: Qwen35CraftConfig
    sequence_length: int
    context_length: int
    precision: Qwen35Precision
    include_lm_head: bool

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def position_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((self.sequence_length,), "int32")

    def full_cache_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def full_ports(self) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(self.full_cache_spec().shape, cache_hmfp=self.precision.cache_hmfp)

    def build(self) -> Qwen35Build:
        from tiiny_export.exporters.llm.qwen3_5.craft.weights import register_mtp_constants

        bindings = nn.ModelBindings()
        program = self._build_program(bindings)
        register_mtp_constants(self, bindings.registry)
        return Qwen35Build(program, bindings.finish())

    def _build_program(self, bindings: nn.ModelBindings) -> tir.Program:
        config = self.config
        s = self.sequence_length
        rope = Qwen35Rope(
            context_length=self.context_length,
            rotary_dim=config.rotary_dim,
            sequence_length=s,
        )
        rope_stage = tir.stage(rope.as_block())
        fusion = Qwen35MTPFusion(config, bits=self.precision.mtp_attention_weights)
        fusion_stage = bindings.bind_model(fusion, prefix="mtp")
        layer = Qwen35FullLayer(
            config,
            sequence_length=s,
            context_length=self.context_length,
            bits=self.precision.mtp_attention_weights,
            ffn_bits=self.precision.mtp_ffn_weights,
            qkvp_bits=self.precision.attention_qkvp,
        )
        layer_stage = bindings.bind_model(
            layer,
            prefix="mtp.layers",
            indices=(0,),
            layer_ports=self.full_ports(),
        )
        head: nn.Model = (
            Qwen35MTPDecodeHead(config, bits=self.precision.head_weights)
            if self.include_lm_head
            else Qwen35MTPNormHead(config)
        )
        head_stage = bindings.bind_model(head)

        builder = tir.GraphBuilder({
            "next_token_embedding": self.hidden_spec(),
            "target_hidden": self.hidden_spec(),
            "time_position_ids": self.position_spec(),
            "height_position_ids": self.position_spec(),
            "width_position_ids": self.position_spec(),
            "valid": self.length_spec(),
            "current": self.length_spec(),
        })
        emb, target_h, t_ids, h_ids, w_ids, valid_h, current_h = builder.inputs
        cos, sin = builder.call(rope_stage, t_ids, h_ids, w_ids, outputs=2)
        h = builder.call(fusion_stage, emb, target_h, outputs=1)
        h = builder.call(layer_stage, h, valid_h, current_h, cos, sin, outputs=1)
        if self.include_lm_head:
            logits, hidden_out = builder.call(head_stage, h, outputs=2)
            return builder.build({"logits": logits, "mtp_hidden_states": hidden_out})
        hidden_out = builder.call(head_stage, h, current_h, outputs=1)
        return builder.build({"mtp_hidden_states": hidden_out})


@dataclass(frozen=True)
class Qwen35GDNCommitGraph:
    """Zero-weight graph applying the accepted verify step to all GDN recurrent states on-device."""

    config: Qwen35CraftConfig
    sequence_length: int

    def __post_init__(self) -> None:
        if not 1 < self.sequence_length < 64:
            raise ValueError("Qwen35GDNCommitGraph requires 1 < sequence_length < 64")

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.config.layer_types) if kind == "linear_attention")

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

    def build(self) -> Qwen35Build:
        config = self.config
        s = self.sequence_length
        linear_indices = self.linear_indices
        num_linear = len(linear_indices)
        conv_dim = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        nv = config.linear_num_value_heads
        dk = config.linear_key_head_dim

        cache_specs = self.linear_cache_specs()
        commit_block = Qwen35GDNCommitLayer(config, sequence_length=s).as_block()
        commit_stages = [tir.stage(commit_block, layer_ports=cache_specs) for _ in linear_indices]

        builder = tir.GraphBuilder({
            "step_onehot": tir.TensorSpec((1, 1, s, 1), "float16"),
            "gdn_conv": tir.TensorSpec((num_linear, conv_dim, config.linear_conv_kernel_dim + s)),
            "gdn_kw": tir.TensorSpec((num_linear, nv, 2 * s, dk)),
            "gdn_da": tir.TensorSpec((num_linear, nv, s, s + 1)),
        })
        step_onehot, gdn_conv, gdn_kw, gdn_da = builder.inputs

        if num_linear == 1:
            conv_slices = (gdn_conv,)
            kw_slices = (gdn_kw,)
            da_slices = (gdn_da,)
        else:
            unpack_block = Qwen35GDNUnpack(num_linear).as_block()
            conv_slices = builder.call(tir.stage(unpack_block), gdn_conv, outputs=num_linear)
            kw_slices = builder.call(tir.stage(unpack_block), gdn_kw, outputs=num_linear)
            da_slices = builder.call(tir.stage(unpack_block), gdn_da, outputs=num_linear)

        conv_outputs: list[tir.TensorHandle] = []
        state_outputs: list[tir.TensorHandle] = []
        for stage, conv_buf, kw_buf, da_buf in zip(commit_stages, conv_slices, kw_slices, da_slices, strict=True):
            conv_out, state_out = builder.call(stage, step_onehot, conv_buf, kw_buf, da_buf, outputs=2)
            conv_outputs.append(conv_out)
            state_outputs.append(state_out)

        outputs: dict[str, tir.TensorHandle] = {}
        for index, value in zip(linear_indices, conv_outputs, strict=True):
            outputs[f"conv_{index}"] = value
        for index, value in zip(linear_indices, state_outputs, strict=True):
            outputs[f"state_{index}"] = value
        return Qwen35Build(builder.build(outputs), nn.ModelBindings().finish())
