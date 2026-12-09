"""Shared single-stream DiT blocks; cache ownership belongs to each graph boundary."""

from dataclasses import dataclass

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
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)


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
class CachePorts:
    key: object
    value: object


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
    def hidden_size(self):
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, config):
        if config.get("patch_size", 1) != 1 or not config.get("causal_condition", True):
            raise ValueError("Qwen-Image 2.1 requires patch_size=1 and causal conditioning")
        result = cls(**{k: config[k] for k in cls.__dataclass_fields__ if k in config})
        if min(result.num_layers, result.num_attention_heads, result.attention_head_dim) < 1:
            raise ValueError("DiT dimensions must be positive")
        if result.attention_head_dim % 64:
            raise ValueError("DiT head width must be a multiple of 64")
        return result


class TextProjection(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int):
        self.text_norm = nn.RMSNorm(config.context_in_dim, eps=config.eps)
        self.in_layer = nn.Linear(config.context_in_dim, config.hidden_size, bits=bits, bias=False)
        self.out_layer = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "text_norm.weight": CheckpointBinding("text_norm.weight", (TensorTransform.add(1),)),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.out_layer(gelu(self.in_layer(self.text_norm(hidden)), approximate=True))


class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int, bits: int):
        self.linear_1 = nn.Linear(256, hidden, bits=bits, bias=False)
        self.linear_2 = nn.Linear(hidden, hidden, bits=bits, bias=False)

    def forward(self, frequency):
        return self.linear_2(silu(self.linear_1(frequency)))


class Conditioning(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int, *, row: int):
        self.row = row
        self.hidden = config.hidden_size
        self.time_text_embed = nn.Module()
        self.time_text_embed.timestep_embedder = TimeEmbedding(self.hidden, bits)
        self.modulation = nn.Module()
        self.modulation.projection = nn.Linear(self.hidden, 4 * self.hidden, bits=bits, bias=False)
        self.set_checkpoint_bindings({"modulation.projection.weight": CheckpointBinding("modulation.1.weight")})

    def forward(self, frequency: Tensor) -> tuple[Tensor, Tensor]:
        conditioning = self.time_text_embed.timestep_embedder(frequency)
        conditioning = slice_tensor(conditioning, 0, self.row, self.row + 1)
        modulation = self.modulation.projection(silu(conditioning))
        return reshape(conditioning, (1, 1, self.hidden)), reshape(modulation, (1, 1, 4 * self.hidden))


class ImageInput(nn.Model):
    def __init__(self, config, bits):
        self.img_in = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=False)

    def forward(self, latents: Tensor) -> Tensor:
        return self.img_in(latents)


class Attention(nn.Module):
    def __init__(self, config, length, bits, *, write_back, causal, linear=nn.Linear):
        self.length, self.heads, self.width = length, config.num_attention_heads, config.attention_head_dim
        hidden = config.hidden_size
        self.to_q = linear(hidden, hidden, bits=bits, bias=False)
        self.to_k = linear(hidden, hidden, bits=bits, bias=False)
        self.to_v = linear(hidden, hidden, bits=bits, bias=False)
        output_linear = _ChannelShardedLinear if causal else linear
        self.to_out = output_linear(hidden, hidden, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.width, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.width, eps=1e-6)
        self.cache = KVCache(write_back=write_back)
        self.causal = causal
        self.attention = FlashAttention(num_heads=self.heads, is_causal=causal)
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

    def forward(self, hidden, cosine, sine, mask, past, current, ports):
        shape = (1, self.length, self.heads, self.width)
        query = RoPE()(self.norm_q(reshape(self.to_q(hidden), shape)), cosine, sine)
        key = RoPE()(self.norm_k(reshape(self.to_k(hidden), shape)), cosine, sine)
        value = transpose(reshape(self.to_v(hidden), shape), (0, 2, 1, 3))
        key = self.cache(transpose(key, (0, 2, 1, 3)), ports.key, valid_length=past, current_length=current)
        value = self.cache(value, ports.value, valid_length=past, current_length=current)
        query = transpose(query, (0, 2, 1, 3))
        if self.causal:
            value = self.attention(query, key, value, past_seq_length=past, current_input_length=current)
        elif self.cache.write_back:
            value = self.attention(query, key, value, mask=mask, past_seq_length=past, current_input_length=current)
        else:
            value = self.attention(query, key, value, mask=mask)
        context = reshape(transpose(value, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        if self.causal:
            # The unit batch axis replicates the head-sharded context before the output projection.
            context = _projection_sharding(context, axis=0)
        return self.to_out(context)


class FeedForward(nn.Module):
    def __init__(self, hidden, intermediate, bits, *, linear=nn.Linear):
        self.proj = linear(hidden, intermediate, bits=bits, bias=False)
        self.gate_layer = linear(hidden, intermediate, bits=bits, bias=False)
        self.out = linear(intermediate, hidden, bits=bits, bias=False)

    def forward(self, hidden):
        return self.out(mul(silu(self.gate_layer(hidden)), self.proj(hidden)))


class TransformerLayer(nn.Model):
    def __init__(
        self, config, length, bits, *, write_back, causal, attention_bits=None, ffn_bits=None, shard_channels=False
    ):
        self.hidden = config.hidden_size
        linear = _ChannelShardedLinear if shard_channels else nn.Linear
        self.img_norm1 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.img_norm2 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.attn = Attention(
            config,
            length,
            bits if attention_bits is None else attention_bits,
            write_back=write_back,
            causal=causal,
            linear=linear,
        )
        self.img_mlp = FeedForward(
            self.hidden, self.hidden * config.mlp_ratio, bits if ffn_bits is None else ffn_bits, linear=linear
        )

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        scale1 = slice_tensor(modulation, -1, 0, self.hidden)
        gate1 = slice_tensor(modulation, -1, self.hidden, 2 * self.hidden)
        scale2 = slice_tensor(modulation, -1, 2 * self.hidden, 3 * self.hidden)
        gate2 = slice_tensor(modulation, -1, 3 * self.hidden, 4 * self.hidden)
        attended = self.attn(mul(self.img_norm1(hidden), add(scale1, 1)), cosine, sine, mask, past, current, ports)
        hidden = add(hidden, mul(tanh(gate1), attended))
        return add(hidden, mul(tanh(gate2), self.img_mlp(mul(self.img_norm2(hidden), add(scale2, 1)))))


class CausalTransformerLayer(TransformerLayer):
    def __init__(self, config, length, bits, *, attention_bits=None, ffn_bits=None):
        super().__init__(
            config, length, bits, write_back=True, causal=True, attention_bits=attention_bits, ffn_bits=ffn_bits
        )

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        cosine: Tensor,
        sine: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        return super().forward(hidden, modulation, cosine, sine, past, past, current, ports)


class PrefixOutput(nn.Model):
    def forward(self, hidden: Tensor) -> Tensor:
        return slice_tensor(hidden, 1, 0, 1)


class TargetOutput(nn.Model):
    def __init__(self, config, bits):
        self.norm_out = nn.Module()
        self.norm_out.norm = nn.LayerNorm(config.hidden_size, eps=config.eps, elementwise_affine=False)
        self.norm_out.linear = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.proj_out = nn.Linear(config.hidden_size, config.out_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        scale = self.norm_out.linear(silu(conditioning))
        return self.proj_out(mul(self.norm_out.norm(hidden), add(scale, 1)))


def cache_ports(config, capacity):
    spec = tir.TensorSpec((1, config.num_attention_heads, capacity, config.attention_head_dim))
    return CachePorts(spec, spec)
