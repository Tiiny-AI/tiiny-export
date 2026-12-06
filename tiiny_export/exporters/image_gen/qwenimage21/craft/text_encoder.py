"""Qwen3-VL pre-norm text states, DeepStack injection and fused DiT text projection."""

from dataclasses import dataclass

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

from .graph import GraphBuilder
from .transformer import CachePorts, TextProjection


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
    def from_dict(cls, data):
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

    def build(self):
        half = self.config.head_dim // 2
        inverse = 1.0 / (self.config.rope_theta ** (np.arange(half, dtype=np.float32) / half))
        angles = np.outer(np.arange(self.length, dtype=np.float32), inverse)
        angles = np.concatenate((angles, angles), axis=-1)
        return np.ascontiguousarray((np.cos(angles) if self.component == "cos" else np.sin(angles)).astype(np.float16))


@dataclass(frozen=True)
class MropeMask:
    config: TextConfig
    axis: int

    def build(self):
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
        cos, sin = self.cos_table.value(), self.sin_table.value()
        cos = add(
            add(
                mul(reshape(gather(cos, time_ids, dim=0), shape), time_mask),
                mul(reshape(gather(cos, height_ids, dim=0), shape), height_mask),
            ),
            mul(reshape(gather(cos, width_ids, dim=0), shape), width_mask),
        )
        sin = add(
            add(
                mul(reshape(gather(sin, time_ids, dim=0), shape), time_mask),
                mul(reshape(gather(sin, height_ids, dim=0), shape), height_mask),
            ),
            mul(reshape(gather(sin, width_ids, dim=0), shape), width_mask),
        )
        return cos, sin


class TextAttention(nn.Module):
    def __init__(self, config: TextConfig, *, sequence_length: int, bits: int, qkvp_bits: int) -> None:
        self.sequence_length = sequence_length
        self.num_heads, self.num_kv_heads, self.head_dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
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
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        sequence, heads, kv_heads, head = self.sequence_length, self.num_heads, self.num_kv_heads, self.head_dim
        query = transpose(self.q_norm(reshape(self.q_proj(hidden), (1, sequence, heads, head))), (0, 2, 1, 3))
        key = transpose(self.k_norm(reshape(self.k_proj(hidden), (1, sequence, kv_heads, head))), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, sequence, kv_heads, head)), (0, 2, 1, 3))
        key = self.cache(self.rope(key, cos, sin), ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)
        result = self.attention(
            self.rope(query, cos, sin), key, value, past_seq_length=valid, current_input_length=current
        )
        return self.o_proj(reshape(transpose(result, (0, 2, 1, 3)), (1, sequence, heads * head)))


class TextMLP(nn.Module):
    def __init__(self, config: TextConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class TextDecoderLayer(nn.Model):
    def __init__(
        self, config: TextConfig, *, sequence_length: int, attention_bits: int, ffn_bits: int, qkvp_bits: int
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = TextAttention(
            config, sequence_length=sequence_length, bits=attention_bits, qkvp_bits=qkvp_bits
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = TextMLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), valid, current, cos, sin, ports))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class TextDeepStack(nn.Model):
    def forward(self, hidden: Tensor, visual: Tensor) -> Tensor:
        return add(hidden, visual)


def build_text_encoder(
    config, transformer, *, length=512, cache_capacity=8192, bits=8, attention_bits=None, ffn_bits=None
):
    if length < 64 or length % 64 or cache_capacity < length or cache_capacity % 64:
        raise ValueError("text chunk and cache must be 64-aligned")
    builder = GraphBuilder(bits)
    rope = builder.stage(TextRope(config, context_length=cache_capacity, sequence_length=length))
    cache = tir.TensorSpec((1, config.num_key_value_heads, cache_capacity, config.head_dim))

    def _make_layer():
        return TextDecoderLayer(
            config,
            sequence_length=length,
            attention_bits=bits if attention_bits is None else attention_bits,
            ffn_bits=bits if ffn_bits is None else ffn_bits,
            qkvp_bits=8,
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
    hidden = tir.TensorSpec((1, length, config.hidden_size))
    position = tir.TensorSpec((length,), "int32")
    scalar = tir.TensorSpec((1,), "int32")

    inputs = {
        "input_embeds": hidden,
        "time_position_ids": position,
        "height_position_ids": position,
        "width_position_ids": position,
        "deepstack_visual_embed_0": hidden,
        "deepstack_visual_embed_1": hidden,
        "deepstack_visual_embed_2": hidden,
        "past_seq_length": scalar,
        "current_input_length": scalar,
    }
    graph = tir.GraphBuilder(inputs)
    h, t_ids, h_ids, w_ids, ds0, ds1, ds2, past_seq_length, current_input_length = graph.inputs
    cos, sin = graph.call(rope, t_ids, h_ids, w_ids, outputs=2)
    visual = (ds0, ds1, ds2)
    for index, layer in enumerate(prefix_layers):
        h = graph.call(layer, h, past_seq_length, current_input_length, cos, sin, outputs=1)
        h = graph.call(deepstack, h, visual[index], outputs=1)
    if tail_layer is not None:
        if tail_count > 1:
            with graph.loop(tail_count):
                h = graph.call(tail_layer, h, past_seq_length, current_input_length, cos, sin, outputs=(h,))
        else:
            h = graph.call(tail_layer, h, past_seq_length, current_input_length, cos, sin, outputs=1)
    forward = graph.build({"projected_encoder_hidden_states": graph.call(projection, h, outputs=1)})
    output = tir.TensorSpec((1, length, transformer.hidden_size))
    return builder.finish(
        f"text_encoder_{length}", "text_encoder", forward, inputs, {"projected_encoder_hidden_states": output}
    )
