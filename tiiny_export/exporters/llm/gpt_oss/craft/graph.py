"""One GPT-OSS craft graph: ABI, precision, and sliding/full IR construction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import tiiny_ir as tir

from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.craft import kv_cache_ports
from tiiny_export.exporters.llm.gpt_oss.craft.model import (
    CachePorts,
    DualCachePorts,
    GptOssCraftConfig,
    GptOssDecoderLayer,
    GptOssHead,
    GptOssMergedLoop,
    GptOssMergedTail,
    GptOssRope,
)


@dataclass(frozen=True)
class GptOssPrecision:
    attention_weights: int
    moe_weights: int
    head_weights: int
    attention_qkvp: int = 8
    cache_hmfp: bool = True

    def __post_init__(self) -> None:
        for name in ("attention_weights", "moe_weights", "head_weights"):
            if getattr(self, name) not in (4, 8):
                raise ValueError(f"{name} must be 4 or 8")
        if self.attention_qkvp not in (8, 16):
            raise ValueError("attention_qkvp must be 8 or 16")
        if type(self.cache_hmfp) is not bool:
            raise ValueError("cache_hmfp must be bool")

    @classmethod
    def from_quant(cls, *, int8: bool, quant_groups: dict[str, Any] | None, cache_hmfp: bool = True) -> GptOssPrecision:
        bits = resolve_quant_bits(int8=int8, quant_groups=quant_groups, moe=True)
        return cls(
            attention_weights=bits["attention"],
            moe_weights=bits["moe"],
            head_weights=bits["base"],
            cache_hmfp=cache_hmfp,
        )

    def to_manifest(self) -> dict[str, Any]:
        return {
            "attention_weights": self.attention_weights,
            "moe_weights": self.moe_weights,
            "head_weights": self.head_weights,
            "attention_qkvp": self.attention_qkvp,
            "cache_hmfp": self.cache_hmfp,
        }


@dataclass(frozen=True)
class GptOssGraph:
    config: GptOssCraftConfig
    sequence_length: int
    context_length: int
    precision: GptOssPrecision
    merge_blocks: bool = False

    def __post_init__(self) -> None:
        if self.sequence_length < 1 or self.context_length < self.sequence_length:
            raise ValueError("require 1 <= sequence_length <= context_length")
        if type(self.merge_blocks) is not bool:
            raise ValueError("merge_blocks must be bool")
        if len(self.config.sliding_indices) != len(self.config.full_indices):
            raise ValueError("gpt-oss layer_types must contain equal sliding/full counts")

    def sliding_cache_length(self) -> int:
        window = self.config.sliding_window
        return ((window + self.sequence_length - 1 + 15) // 16) * 16

    def hidden_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, self.sequence_length, self.config.hidden_size))

    def cache_spec(self, *, sliding: bool) -> tir.TensorSpec:
        # ONNX keeps the physical cache at full context for both layer types.
        # KVCache itself exposes only window + current for sliding attention.
        return tir.TensorSpec((1, self.config.num_key_value_heads, self.context_length, self.config.head_dim))

    def length_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1,), "int32")

    def rope_table_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((self.context_length, self.config.head_dim))

    def logits_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, 1, self.config.vocab_size))

    def layer_ports(self, *, sliding: bool) -> CachePorts[tir.TensorSpec]:
        return kv_cache_ports(
            self.cache_spec(sliding=sliding).shape,
            cache_hmfp=(not sliding and self.precision.cache_hmfp),
        )

    def dual_layer_ports(self) -> DualCachePorts[tir.TensorSpec]:
        sliding = self.layer_ports(sliding=True)
        full = self.layer_ports(sliding=False)
        return DualCachePorts(sliding.key, sliding.value, full.key, full.value)

    def mask_spec(self) -> tir.TensorSpec:
        return tir.TensorSpec((1, 1, self.sequence_length, self.sliding_cache_length()), "float16")

    def weight_registry(self):
        """Register logical weights, including fused GPT-OSS expert tensors."""
        from tiiny_export.exporters.llm.gpt_oss.craft.weights import build_registry

        return build_registry(self)

    def constant_catalog(self):
        return self.weight_registry().catalog()

    def _decoder(self, *, sliding: bool, last_token: bool = False, rope_external: bool = False) -> GptOssDecoderLayer:
        return GptOssDecoderLayer(
            self.config,
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            sliding_window=self.config.sliding_window if sliding else None,
            attention_bits=self.precision.attention_weights,
            moe_bits=self.precision.moe_weights,
            attention_qkvp_bits=self.precision.attention_qkvp,
            last_token=last_token,
            rope_external=rope_external,
        )

    def build_program(self) -> tir.Program:
        return self.program

    @cached_property
    def program(self) -> tir.Program:
        sliding_indices = self.config.sliding_indices
        full_indices = self.config.full_indices
        pairs = len(full_indices) - 1
        if pairs < 0 or len(sliding_indices) != len(full_indices):
            raise ValueError("gpt-oss requires paired sliding/full layers")

        hidden = self.hidden_spec()
        length = self.length_spec()
        mask = self.mask_spec()
        builder = tir.GraphBuilder({"hidden": hidden, "past": length, "current": length, "mask": mask})
        h, past, current, mask_h = builder.inputs

        if not self.merge_blocks:
            head = GptOssHead(self.config, bits=self.precision.head_weights)
            head_stage = tir.stage(head.as_block(), steps=1, constants=(head.weights(logical_prefix="head"),))
            sliding_tail = self._decoder(sliding=True)
            tail_stage = tir.stage(
                sliding_tail.as_block(),
                steps=1,
                capacity=1,
                constants=sliding_tail.layer_weights(
                    prefix="layers", checkpoint_prefix="model.layers", indices=(sliding_indices[-1],)
                ),
                layer_ports=self.layer_ports(sliding=True),
            )
            last_layer = self._decoder(sliding=False, last_token=True)
            last_stage = tir.stage(
                last_layer.as_block(),
                steps=1,
                capacity=1,
                constants=last_layer.layer_weights(
                    prefix="layers", checkpoint_prefix="model.layers", indices=(full_indices[-1],)
                ),
                layer_ports=self.layer_ports(sliding=False),
            )
            if pairs > 0:
                sliding_layer = self._decoder(sliding=True)
                sliding_stage = tir.stage(
                    sliding_layer.as_block(),
                    steps=pairs,
                    capacity=pairs,
                    constants=sliding_layer.layer_weights(
                        prefix="layers", checkpoint_prefix="model.layers", indices=sliding_indices[:-1]
                    ),
                    layer_ports=self.layer_ports(sliding=True),
                )
                full_layer = self._decoder(sliding=False)
                full_stage = tir.stage(
                    full_layer.as_block(),
                    steps=pairs,
                    capacity=pairs,
                    constants=full_layer.layer_weights(
                        prefix="layers", checkpoint_prefix="model.layers", indices=full_indices[:-1]
                    ),
                    layer_ports=self.layer_ports(sliding=False),
                )
                with builder.loop(pairs):
                    h = builder.call(sliding_stage, h, past, current, mask_h, outputs=(h,))
                    h = builder.call(full_stage, h, past, current, outputs=(h,))
            h = builder.call(tail_stage, h, past, current, mask_h, outputs=1)
            h = builder.call(last_stage, h, past, current, outputs=1)
            return builder.build({"logits": builder.call(head_stage, h, outputs=1)})

        rope = GptOssRope(
            sequence_length=self.sequence_length,
            context_length=self.context_length,
            head_dim=self.config.head_dim,
        )
        rope_stage = tir.stage(rope.as_block(), steps=1)
        cos, sin = builder.call(rope_stage, past, outputs=2)

        if pairs > 0:
            merged_loop = GptOssMergedLoop(
                self._decoder(sliding=True, rope_external=True),
                self._decoder(sliding=False, rope_external=True),
            )
            loop_stage = tir.stage(
                merged_loop.as_block(),
                steps=pairs,
                capacity=pairs,
                constants=merged_loop.weights_for(tuple(zip(sliding_indices[:-1], full_indices[:-1], strict=True))),
                layer_ports=self.dual_layer_ports(),
            )
            with builder.loop(pairs):
                h = builder.call(loop_stage, h, past, current, mask_h, cos, sin, outputs=(h,))

        merged_tail = GptOssMergedTail(
            self._decoder(sliding=True, rope_external=True),
            self._decoder(sliding=False, last_token=True, rope_external=True),
            GptOssHead(self.config, bits=self.precision.head_weights),
        )
        tail_stage = tir.stage(
            merged_tail.as_block(),
            steps=1,
            capacity=1,
            constants=(merged_tail.weights_for(sliding_indices[-1], full_indices[-1]),),
            layer_ports=self.dual_layer_ports(),
        )
        return builder.build({"logits": builder.call(tail_stage, h, past, current, mask_h, cos, sin, outputs=1)})
