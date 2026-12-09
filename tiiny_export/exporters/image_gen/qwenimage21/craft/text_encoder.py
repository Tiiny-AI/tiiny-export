"""Qwen3-VL pre-norm text states, DeepStack injection and fused DiT text projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    DerivedConstant,
    FlashAttention,
    Tensor,
    add,
    gather,
    mul,
    nn,
    reshape,
    silu,
    transpose,
)

from tiiny_export.exporters.common.craft.graph import GraphBuilder
from .transformer import CachePorts, TextProjection, TransformerConfig


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextConfig:
        data = data.get("text_config", data)
        rope = data.get("rope_parameters", data.get("rope_scaling", {}))
        if not rope.get("mrope_interleaved", True) or data.get("attention_bias", False):
            raise ValueError("only interleaved M-RoPE and bias-free Qwen3-VL text attention are supported")
        values = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        values["rope_theta"] = rope.get("rope_theta", data.get("rope_theta", 5000000.0))
        values["mrope_section"] = tuple(rope.get("mrope_section", data.get("mrope_section", (24, 20, 20))))
        result = cls(**values)
        if sum(result.mrope_section) != result.head_dim // 2 or result.head_dim % 64:
            raise ValueError("M-RoPE sections must partition a 64-aligned head")
        if result.num_hidden_layers < 3 or result.num_attention_heads % result.num_key_value_heads:
            raise ValueError("text encoder requires three DeepStack layers and integral GQA")
        return result


@dataclass(frozen=True)
class RopeTable:
    config: TextConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        half = self.config.head_dim // 2
        inverse = 1.0 / (self.config.rope_theta ** (np.arange(half, dtype=np.float32) / half))
        angles = np.outer(np.arange(self.length, dtype=np.float32), inverse)
        angles = np.concatenate((angles, angles), axis=-1)
        table = np.cos(angles) if self.component == "cos" else np.sin(angles)
        return np.ascontiguousarray(table.astype(np.float16))


@dataclass(frozen=True)
class MropeMask:
    config: TextConfig
    axis: int

    def build(self) -> np.ndarray:
        half = self.config.head_dim // 2
        owners = np.zeros(half, dtype=np.int32)
        owners[1 : min(3 * self.config.mrope_section[1], half) : 3] = 1
        owners[2 : min(3 * self.config.mrope_section[2], half) : 3] = 2
        mask = (owners == self.axis).astype(np.float16)
        return np.concatenate((mask, mask))


class TextRope(nn.Model):
    def __init__(self, config: TextConfig, *, context_length: int, sequence_length: int) -> None:
        self.sequence_length = sequence_length
        self.head_dim = config.head_dim
        self.cos_table = DerivedConstant(
            "qwen_image.text.rotary.cos",
            (context_length, config.head_dim),
            "float16",
            RopeTable(config, context_length, "cos"),
        )
        self.sin_table = DerivedConstant(
            "qwen_image.text.rotary.sin",
            (context_length, config.head_dim),
            "float16",
            RopeTable(config, context_length, "sin"),
        )
        self.time_mask = DerivedConstant(
            "qwen_image.text.rotary.time_mask", (config.head_dim,), "float16", MropeMask(config, 0)
        )
        self.height_mask = DerivedConstant(
            "qwen_image.text.rotary.height_mask", (config.head_dim,), "float16", MropeMask(config, 1)
        )
        self.width_mask = DerivedConstant(
            "qwen_image.text.rotary.width_mask", (config.head_dim,), "float16", MropeMask(config, 2)
        )

    def forward(self, time_ids: Tensor, height_ids: Tensor, width_ids: Tensor) -> tuple[Tensor, Tensor]:
        shape = (1, 1, self.sequence_length, self.head_dim)
        time_mask = reshape(self.time_mask.value(), (1, 1, 1, self.head_dim))
        height_mask = reshape(self.height_mask.value(), (1, 1, 1, self.head_dim))
        width_mask = reshape(self.width_mask.value(), (1, 1, 1, self.head_dim))
        cos_table, sin_table = self.cos_table.value(), self.sin_table.value()

        t_cos = mul(reshape(gather(cos_table, time_ids, dim=0), shape), time_mask)
        h_cos = mul(reshape(gather(cos_table, height_ids, dim=0), shape), height_mask)
        w_cos = mul(reshape(gather(cos_table, width_ids, dim=0), shape), width_mask)
        cos = add(add(t_cos, h_cos), w_cos)

        t_sin = mul(reshape(gather(sin_table, time_ids, dim=0), shape), time_mask)
        h_sin = mul(reshape(gather(sin_table, height_ids, dim=0), shape), height_mask)
        w_sin = mul(reshape(gather(sin_table, width_ids, dim=0), shape), width_mask)
        sin = add(add(t_sin, h_sin), w_sin)
        return cos, sin


class TextAttention(nn.Module):
    def __init__(self, config: TextConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = nn.RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            q_bits=8,
            k_bits=8,
            v_bits=8,
            p_bits=8,
        )

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        seq, heads, kv_heads, head = self.sequence_length, self.num_heads, self.num_kv_heads, self.head_dim
        q_normed = self.q_norm(reshape(self.q_proj(hidden), (1, seq, heads, head)))
        k_normed = self.k_norm(reshape(self.k_proj(hidden), (1, seq, kv_heads, head)))
        query = self.rope(transpose(q_normed, (0, 2, 1, 3)), cos, sin)
        key = self.rope(transpose(k_normed, (0, 2, 1, 3)), cos, sin)
        value = transpose(reshape(self.v_proj(hidden), (1, seq, kv_heads, head)), (0, 2, 1, 3))

        key = self.cache(key, ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)

        attended = self.attention(query, key, value, past_seq_length=valid, current_input_length=current)
        context = reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, heads * head))
        return self.o_proj(context)


class TextMLP(nn.Module):
    def __init__(self, config: TextConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = silu(self.gate_proj(hidden))
        up = self.up_proj(hidden)
        return self.down_proj(mul(gated, up))


class TextDecoderLayer(nn.Model):
    def __init__(self, config: TextConfig, *, sequence_length: int, attention_bits: int, ffn_bits: int) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = TextAttention(config, sequence_length=sequence_length, bits=attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = TextMLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = self.self_attn(self.input_layernorm(hidden), valid, current, cos, sin, ports)
        hidden = add(hidden, attended)
        mlp_out = self.mlp(self.post_attention_layernorm(hidden))
        return add(hidden, mlp_out)


class TextDeepStack(nn.Model):
    def forward(self, hidden: Tensor, visual: Tensor) -> Tensor:
        return add(hidden, visual)


def compose_text_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TextConfig,
    transformer: TransformerConfig,
    *,
    input_embeds: tir.TensorHandle,
    time_position_ids: tir.TensorHandle,
    height_position_ids: tir.TensorHandle,
    width_position_ids: tir.TensorHandle,
    deepstack_visual_embeds: tuple[tir.TensorHandle, tir.TensorHandle, tir.TensorHandle],
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    length: int,
    cache_capacity: int,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> tir.TensorHandle:
    """Register Qwen3-VL text stages, DeepStack prefix taps, and fused DiT projection."""
    rope = builder.stage(TextRope(config, context_length=cache_capacity, sequence_length=length))
    cache = tir.TensorSpec((1, config.num_key_value_heads, cache_capacity, config.head_dim))

    def _make_layer() -> TextDecoderLayer:
        return TextDecoderLayer(
            config,
            sequence_length=length,
            attention_bits=bits if attention_bits is None else attention_bits,
            ffn_bits=bits if ffn_bits is None else ffn_bits,
        )

    prefix_count = min(3, config.num_hidden_layers)
    prefix_layers = tuple(
        builder.stage(
            _make_layer(),
            "text_encoder.model.language_model.layers",
            indices=(index,),
            layer_ports=CachePorts(cache, cache),
        )
        for index in range(prefix_count)
    )
    tail_count = config.num_hidden_layers - prefix_count
    tail_layer = (
        builder.stage(
            _make_layer(),
            "text_encoder.model.language_model.layers",
            indices=range(prefix_count, config.num_hidden_layers),
            layer_ports=CachePorts(cache, cache),
        )
        if tail_count > 0
        else None
    )
    deepstack = builder.stage(TextDeepStack())
    projection = builder.stage(TextProjection(transformer, bits), "transformer.txt_in")

    cos, sin = graph.call(rope, time_position_ids, height_position_ids, width_position_ids, outputs=2)
    hidden_state = input_embeds
    for index, layer in enumerate(prefix_layers):
        hidden_state = graph.call(
            layer, hidden_state, past_seq_length, current_input_length, cos, sin, outputs=1
        )
        hidden_state = graph.call(deepstack, hidden_state, deepstack_visual_embeds[index], outputs=1)
    if tail_layer is not None:
        if tail_count > 1:
            with graph.loop(tail_count):
                hidden_state = graph.call(
                    tail_layer,
                    hidden_state,
                    past_seq_length,
                    current_input_length,
                    cos,
                    sin,
                    outputs=(hidden_state,),
                )
        else:
            hidden_state = graph.call(
                tail_layer, hidden_state, past_seq_length, current_input_length, cos, sin, outputs=1
            )
    return graph.call(projection, hidden_state, outputs=1)
