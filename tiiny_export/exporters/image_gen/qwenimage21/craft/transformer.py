"""Shared single-stream DiT blocks and prefix graph composers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmint

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    KVCache,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    gelu,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    tanh,
    transpose,
)
from tiiny_craft.runtime.dispatch import operation, register
from tiiny_export.exporters.common.craft.graph import (
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)


T = TypeVar("T")


def _lower_projection_sharding(value: ir.Value, *, axis: int) -> ir.Value:
    hmint.register_dialect(ir.Context.current)
    return hmint.PseudoOp([value.type], [value], cycles=1, layout_str="", sharding_axis=axis).result


@operation(_lower_projection_sharding)
def _projection_sharding(value: Tensor, *, axis: int) -> Tensor: ...


@register(_projection_sharding)
def _torch_projection_sharding(_, value: Tensor, *, axis: int) -> Tensor:
    del axis
    return value


class _ChannelShardedLinear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return _projection_sharding(super().forward(x), axis=2)


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class TransformerConfig:
    num_attention_heads: int = 32
    attention_head_dim: int = 128
    num_layers: int = 32
    in_channels: int = 64
    out_channels: int = 64
    context_in_dim: int = 4096
    mlp_ratio: int = 3
    eps: float = 1e-6

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        if config.get("patch_size", 1) != 1 or not config.get("causal_condition", True):
            raise ValueError("Qwen-Image 2.1 requires patch_size=1 and causal conditioning")
        result = cls(**{k: config[k] for k in cls.__dataclass_fields__ if k in config})
        if min(result.num_layers, result.num_attention_heads, result.attention_head_dim) < 1:
            raise ValueError("DiT dimensions must be positive")
        if result.attention_head_dim % 64:
            raise ValueError("DiT head width must be a multiple of 64")
        return result


class TextProjection(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.text_norm = nn.RMSNorm(config.context_in_dim, eps=config.eps)
        self.in_layer = nn.Linear(config.context_in_dim, config.hidden_size, bits=bits, bias=False)
        self.out_layer = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "text_norm.weight": CheckpointBinding("text_norm.weight", (TensorTransform.add(1),)),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        normed = self.text_norm(hidden)
        activated = gelu(self.in_layer(normed), approximate=True)
        return self.out_layer(activated)


class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int, bits: int) -> None:
        self.linear_1 = nn.Linear(256, hidden, bits=bits, bias=False)
        self.linear_2 = nn.Linear(hidden, hidden, bits=bits, bias=False)

    def forward(self, frequency: Tensor) -> Tensor:
        return self.linear_2(silu(self.linear_1(frequency)))


class TimeTextEmbed(nn.Module):
    def __init__(self, hidden: int, bits: int) -> None:
        self.timestep_embedder = TimeEmbedding(hidden, bits)

    def forward(self, frequency: Tensor) -> Tensor:
        return self.timestep_embedder(frequency)


class Modulation(nn.Module):
    def __init__(self, hidden: int, bits: int) -> None:
        self.projection = nn.Linear(hidden, 4 * hidden, bits=bits, bias=False)
        self.set_checkpoint_bindings({"projection.weight": CheckpointBinding("1.weight")})

    def forward(self, conditioning: Tensor) -> Tensor:
        return self.projection(silu(conditioning))


class Conditioning(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int, *, row: int) -> None:
        self.row = row
        self.hidden = config.hidden_size
        self.time_text_embed = TimeTextEmbed(self.hidden, bits)
        self.modulation = Modulation(self.hidden, bits)

    def forward(self, frequency: Tensor) -> tuple[Tensor, Tensor]:
        embedded = self.time_text_embed(frequency)
        conditioning = slice_tensor(embedded, 0, self.row, self.row + 1)
        modulation = self.modulation(conditioning)
        return reshape(conditioning, (1, 1, self.hidden)), reshape(modulation, (1, 1, 4 * self.hidden))


class ImageInput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.img_in = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=False)

    def forward(self, latents: Tensor) -> Tensor:
        return self.img_in(latents)


class Attention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        causal: bool,
        linear: type[nn.Linear] = nn.Linear,
    ) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.width = config.attention_head_dim
        hidden = config.hidden_size
        self.to_q = linear(hidden, hidden, bits=bits, bias=False)
        self.to_k = linear(hidden, hidden, bits=bits, bias=False)
        self.to_v = linear(hidden, hidden, bits=bits, bias=False)
        self.to_out = _ChannelShardedLinear(hidden, hidden, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.width, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.width, eps=1e-6)
        self.rope = RoPE()
        self.cache = KVCache(write_back=True)
        self.causal = causal
        self.attention = FlashAttention(num_heads=self.heads, is_causal=causal)
        self._configure_bindings(hidden)

    def _configure_bindings(self, hidden: int) -> None:
        projection = interleaved_to_half_rotate_proj(self.heads, self.width, hidden)
        norm = interleaved_to_half_rotate_norm(self.width)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", projection),
                "to_k.weight": CheckpointBinding("to_k.weight", projection),
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor | None,
        past: Tensor,
        current: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        shape = (1, self.length, self.heads, self.width)
        q_normed = self.norm_q(reshape(self.to_q(hidden), shape))
        k_normed = self.norm_k(reshape(self.to_k(hidden), shape))
        query = transpose(self.rope(q_normed, cosine, sine), (0, 2, 1, 3))
        key = transpose(self.rope(k_normed, cosine, sine), (0, 2, 1, 3))
        value = transpose(reshape(self.to_v(hidden), shape), (0, 2, 1, 3))

        key = self.cache(key, ports.key, valid_length=past, current_length=current)
        value = self.cache(value, ports.value, valid_length=past, current_length=current)

        if self.causal:
            attended = self.attention(query, key, value, past_seq_length=past, current_input_length=current)
        else:
            attended = self.attention(query, key, value, mask=mask, past_seq_length=past, current_input_length=current)

        context = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        if self.causal:
            # The unit batch axis replicates the head-sharded context before the output projection.
            context = _projection_sharding(context, axis=0)
        return self.to_out(context)


class FeedForward(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        bits: int,
        *,
        linear: type[nn.Linear] = nn.Linear,
    ) -> None:
        self.proj = linear(hidden, intermediate, bits=bits, bias=False)
        self.gate_layer = linear(hidden, intermediate, bits=bits, bias=False)
        self.out = linear(intermediate, hidden, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = silu(self.gate_layer(hidden))
        projected = self.proj(hidden)
        return self.out(mul(gated, projected))


class TransformerLayer(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        causal: bool = False,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.hidden = config.hidden_size
        # Non-causal image prefix shards channels to align physical weights with the windowed target graph.
        linear = nn.Linear if causal else _ChannelShardedLinear
        self.img_norm1 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.img_norm2 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.attn = Attention(
            config,
            length,
            bits if attention_bits is None else attention_bits,
            causal=causal,
            linear=linear,
        )
        self.img_mlp = FeedForward(
            self.hidden,
            self.hidden * config.mlp_ratio,
            bits if ffn_bits is None else ffn_bits,
            linear=linear,
        )

    def _forward_block(
        self,
        hidden: Tensor,
        modulation: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor | None,
        past: Tensor,
        current: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        scale1 = slice_tensor(modulation, -1, 0, self.hidden)
        gate1 = slice_tensor(modulation, -1, self.hidden, 2 * self.hidden)
        scale2 = slice_tensor(modulation, -1, 2 * self.hidden, 3 * self.hidden)
        gate2 = slice_tensor(modulation, -1, 3 * self.hidden, 4 * self.hidden)

        normed1 = mul(self.img_norm1(hidden), add(scale1, 1))
        attended = self.attn(normed1, cosine, sine, mask, past, current, ports)
        hidden = add(hidden, mul(tanh(gate1), attended))

        normed2 = mul(self.img_norm2(hidden), add(scale2, 1))
        mlp_out = self.img_mlp(normed2)
        return add(hidden, mul(tanh(gate2), mlp_out))

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        return self._forward_block(hidden, modulation, cosine, sine, mask, past, current, ports)


class CausalTransformerLayer(TransformerLayer):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        super().__init__(
            config,
            length,
            bits,
            causal=True,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        cosine: Tensor,
        sine: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        return self._forward_block(hidden, modulation, cosine, sine, None, past, current, ports)


class PrefixOutput(nn.Model):
    def forward(self, hidden: Tensor) -> Tensor:
        return slice_tensor(hidden, 1, 0, 1)


def cache_ports(config: TransformerConfig, capacity: int) -> CachePorts[tir.TensorSpec]:
    spec = tir.TensorSpec((1, config.num_attention_heads, capacity, config.attention_head_dim))
    return CachePorts(spec, spec)


def compose_prefix_text(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    token_states: tir.TensorHandle,
    timestep_frequency: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    length: int,
    prefix_capacity: int,
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Register stages and wire the causal prefix-text DiT loop."""
    conditioning = builder.stage(Conditioning(config, bits, row=1), "transformer")
    layers = builder.stage(
        CausalTransformerLayer(config, length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        "transformer.transformer_blocks",
        indices=range(config.num_layers),
        layer_ports=cache_ports(config, prefix_capacity),
    )
    output = builder.stage(PrefixOutput(), "transformer")

    _, modulation = graph.call(conditioning, timestep_frequency, outputs=2)
    with graph.loop(config.num_layers):
        token_states = graph.call(
            layers,
            token_states,
            modulation,
            rope_cos,
            rope_sin,
            past_seq_length,
            current_input_length,
            outputs=(token_states,),
        )
    return graph.call(output, token_states, outputs=1)


def compose_prefix_image(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    token_states: tir.TensorHandle,
    timestep_frequency: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    length: int,
    prefix_capacity: int,
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Register stages and wire the non-causal condition-image prefix DiT loop."""
    conditioning = builder.stage(Conditioning(config, bits, row=1), "transformer")
    projection = builder.stage(ImageInput(config, bits), "transformer")
    # Match the windowed target's physical projection weights at the larger prefix shape.
    layers = builder.stage(
        TransformerLayer(
            config,
            length,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "transformer.transformer_blocks",
        indices=range(config.num_layers),
        layer_ports=cache_ports(config, prefix_capacity),
    )
    output = builder.stage(PrefixOutput(), "transformer")

    _, modulation = graph.call(conditioning, timestep_frequency, outputs=2)
    hidden = graph.call(projection, token_states, outputs=1)
    with graph.loop(config.num_layers):
        hidden = graph.call(
            layers,
            hidden,
            modulation,
            rope_cos,
            rope_sin,
            attention_mask,
            past_seq_length,
            current_input_length,
            outputs=(hidden,),
        )
    return graph.call(output, hidden, outputs=1)
