"""MiniMax H3 Image VAE encoder (folded single-frame 3D->2D CNN) and 2D ViT decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    FlashAttention,
    QuantizationPolicy,
    RMSNorm,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    concat,
    constant,
    mul,
    nn,
    pad,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class VAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 24
    block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024)
    layers_per_block: int = 2
    spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1)
    norm_num_groups: int = 32
    norm_eps: float = 1e-6
    spatial_padding_mode: str = "reflect"
    decoder_num_layers: int = 24
    decoder_num_attention_heads: int = 16
    decoder_attention_head_dim: int = 64
    decoder_num_register_tokens: int = 4
    decoder_ffn_mult: int = 4
    decoder_rope_theta: float = 100.0
    decoder_rope_dim_ratio: float = 0.5
    decoder_norm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, data: dict) -> VAEConfig:
        values = {name: data[name] for name in cls.__dataclass_fields__ if name in data and data[name] is not None}
        for key in ("block_out_channels", "spatial_downsample_factors"):
            if key in values:
                values[key] = tuple(int(v) for v in values[key])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            not self.block_out_channels
            or len(self.block_out_channels) != len(self.spatial_downsample_factors)
            or min(self.block_out_channels) <= 0
            or self.layers_per_block < 1
        ):
            raise ValueError("MiniMax H3 Image VAE block configuration is invalid")
        if self.decoder_attention_head_dim % 64 or self.decoder_rotary_dim % 4:
            raise ValueError("MiniMax H3 Image VAE decoder requires 64-aligned head_dim and 2D rotary_dim % 4 == 0")

    @property
    def spatial_compression_ratio(self) -> int:
        ratio = 1
        for factor in self.spatial_downsample_factors:
            ratio *= factor
        return ratio

    @property
    def decoder_hidden_size(self) -> int:
        return self.decoder_num_attention_heads * self.decoder_attention_head_dim

    @property
    def decoder_ffn_dim(self) -> int:
        return self.decoder_hidden_size * self.decoder_ffn_mult

    @property
    def decoder_rotary_dim(self) -> int:
        return int(self.decoder_attention_head_dim * self.decoder_rope_dim_ratio)


def _partial_rope_permutation(head_dim: int, rotary_dim: int) -> tuple[int, ...]:
    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    return (
        *range(0, half),
        *range(rotary_dim, rotary_dim + tail // 2),
        *range(half, rotary_dim),
        *range(rotary_dim + tail // 2, head_dim),
    )


class _FoldedCausalConv2d(nn.Module):
    """Single-frame folded 3D causal conv -> 2D conv (uses final temporal plane index 2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        spatial_padding: int = 1,
        spatial_padding_mode: str = "reflect",
        temporal_kernel: int = 3,
        bits: int = 8,
    ) -> None:
        self.spatial_padding = spatial_padding
        self.spatial_padding_mode = spatial_padding_mode
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            bias=True,
            precision=precision,
        )
        transforms: tuple[TensorTransform, ...]
        if temporal_kernel > 1:
            transforms = (
                TensorTransform.narrow(axis=2, start=temporal_kernel - 1, length=1),
                TensorTransform("reshape", (out_channels, in_channels, kernel_size, kernel_size)),
            )
        else:
            transforms = (TensorTransform("reshape", (out_channels, in_channels, kernel_size, kernel_size)),)
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding("weight", transforms),
                "conv.bias": CheckpointBinding("bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        if self.spatial_padding > 0:
            p = self.spatial_padding
            hidden = pad(hidden, (p, p, p, p), mode=self.spatial_padding_mode)
        return self.conv(hidden)


class H3VAEEncoderResnet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, config: VAEConfig, bits: int) -> None:
        self.norm1 = nn.GroupNorm(config.norm_num_groups, in_channels, eps=config.norm_eps)
        self.conv1 = _FoldedCausalConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding=1,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=3,
            bits=bits,
        )
        self.norm2 = nn.GroupNorm(config.norm_num_groups, out_channels, eps=config.norm_eps)
        self.conv2 = _FoldedCausalConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            spatial_padding=1,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=3,
            bits=bits,
        )
        self.conv_shortcut = (
            _FoldedCausalConv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                spatial_padding=0,
                spatial_padding_mode=config.spatial_padding_mode,
                temporal_kernel=1,
                bits=bits,
            )
            if in_channels != out_channels
            else None
        )

    def forward(self, hidden: Tensor) -> Tensor:
        residual = hidden if self.conv_shortcut is None else self.conv_shortcut(hidden)
        h = self.conv1(silu(self.norm1(hidden)))
        h = self.conv2(silu(self.norm2(h)))
        return add(residual, h)


class H3VAEEncoderDownsample(nn.Module):
    def __init__(self, channels: int, config: VAEConfig, bits: int) -> None:
        self.spatial_padding_mode = config.spatial_padding_mode
        self.conv = _FoldedCausalConv2d(
            channels,
            channels,
            kernel_size=3,
            stride=2,
            spatial_padding=0,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=3,
            bits=bits,
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.conv(pad(hidden, (0, 1, 0, 1), mode=self.spatial_padding_mode))


class H3VAEEncoderDownBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        downsample: bool,
        config: VAEConfig,
        bits: int,
    ) -> None:
        resnets = []
        current = in_channels
        for _ in range(config.layers_per_block):
            resnets.append(H3VAEEncoderResnet(current, out_channels, config, bits))
            current = out_channels
        self.resnets = nn.ModuleList(resnets)
        self.downsamplers = (
            nn.ModuleList([H3VAEEncoderDownsample(out_channels, config, bits)]) if downsample else None
        )

    def forward(self, hidden: Tensor) -> Tensor:
        for resnet in self.resnets:
            hidden = resnet(hidden)
        if self.downsamplers is not None:
            hidden = self.downsamplers[0](hidden)
        return hidden


class H3VAEEncoderBody(nn.Module):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        self.conv_in = _FoldedCausalConv2d(
            config.in_channels,
            config.block_out_channels[0],
            kernel_size=3,
            stride=1,
            spatial_padding=1,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=3,
            bits=bits,
        )
        blocks = []
        current = config.block_out_channels[0]
        for out_ch, spatial_factor in zip(
            config.block_out_channels, config.spatial_downsample_factors, strict=True
        ):
            blocks.append(
                H3VAEEncoderDownBlock(
                    current,
                    out_ch,
                    downsample=spatial_factor == 2,
                    config=config,
                    bits=bits,
                )
            )
            current = out_ch
        self.down_blocks = nn.ModuleList(blocks)
        self.norm_out = nn.GroupNorm(config.norm_num_groups, current, eps=config.norm_eps)
        self.conv_out = _FoldedCausalConv2d(
            current,
            2 * config.latent_channels,
            kernel_size=3,
            stride=1,
            spatial_padding=1,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=3,
            bits=bits,
        )

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.conv_in(hidden)
        for block in self.down_blocks:
            hidden = block(hidden)
        return self.conv_out(silu(self.norm_out(hidden)))


class H3VAEEncodeGraph(nn.Model):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        self.encoder = H3VAEEncoderBody(config, bits)
        self.quant_conv = _FoldedCausalConv2d(
            2 * config.latent_channels,
            2 * config.latent_channels,
            kernel_size=1,
            stride=1,
            spatial_padding=0,
            spatial_padding_mode=config.spatial_padding_mode,
            temporal_kernel=1,
            bits=bits,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.quant_conv(self.encoder(hidden_states))


@dataclass(frozen=True)
class _OnesVector:
    width: int

    def build(self) -> np.ndarray:
        return np.ones((self.width,), dtype=np.float16)


@dataclass(frozen=True)
class _VAEDecoderRopeTable:
    height: int
    width: int
    num_register_tokens: int
    head_dim: int
    rope_dim_ratio: float
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        dim = int(self.head_dim * self.rope_dim_ratio)
        num_axes = 2
        inv_freq = 1.0 / (self.rope_theta ** np.arange(0.0, 1.0, 2 * num_axes / dim, dtype=np.float32))
        gy = 2.0 * ((np.arange(self.height, dtype=np.float32) + 0.5) / self.height) - 1.0
        gx = 2.0 * ((np.arange(self.width, dtype=np.float32) + 0.5) / self.width) - 1.0
        yy, xx = np.meshgrid(gy, gx, indexing="ij")
        pos = np.stack([yy.reshape(-1), xx.reshape(-1)], axis=-1)[None, :, :]
        suffix = np.zeros((1, self.num_register_tokens + 1, 2), dtype=np.float32)
        pos = np.concatenate([pos, suffix], axis=1)
        angles = 2.0 * math.pi * pos[:, :, :, None] * inv_freq[None, None, None, :]
        angles = angles.reshape(1, pos.shape[1], -1)
        angles = np.concatenate([angles, angles], axis=-1)[:, :, None, :]
        table = np.sin(angles) if self.sine else np.cos(angles)
        tail = self.head_dim - dim
        if tail > 0:
            half_tail = tail // 2
            pad_val = np.zeros((*table.shape[:-1], half_tail), dtype=np.float32) if self.sine else np.ones(
                (*table.shape[:-1], half_tail), dtype=np.float32
            )
            table = np.concatenate([table[..., : dim // 2], pad_val, table[..., dim // 2 :], pad_val], axis=-1)
        return np.ascontiguousarray(table.astype(np.float16))


class H3VAEDecoderEntry(nn.Model):
    def __init__(self, config: VAEConfig, latent_h: int, latent_w: int, bits: int) -> None:
        self.patches = latent_h * latent_w
        self.latent_channels = config.latent_channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.post_quant_conv = nn.Conv2d(
            config.latent_channels,
            config.latent_channels,
            1,
            bias=True,
            precision=precision,
        )
        if config.latent_channels % 64 == 0:
            self.proj_in = nn.Linear(config.latent_channels, config.decoder_hidden_size, bias=True, bits=bits)
        else:
            # latent_channels=24 is not 64-aligned; keep this tiny entry projection in FP16.
            self.proj_in = nn.Linear(config.latent_channels, config.decoder_hidden_size, bias=True, precision=None)
        self.suffix_tokens = nn.Parameter((1, config.decoder_num_register_tokens + 1, config.decoder_hidden_size))
        seq_len = self.patches + config.decoder_num_register_tokens + 1
        self.rope_cos = DerivedConstant(
            f"vae_decode.rope.cos.{latent_h}x{latent_w}",
            (1, seq_len, 1, config.decoder_attention_head_dim),
            "float16",
            _VAEDecoderRopeTable(
                latent_h,
                latent_w,
                config.decoder_num_register_tokens,
                config.decoder_attention_head_dim,
                config.decoder_rope_dim_ratio,
                config.decoder_rope_theta,
                sine=False,
            ),
        )
        self.rope_sin = DerivedConstant(
            f"vae_decode.rope.sin.{latent_h}x{latent_w}",
            (1, seq_len, 1, config.decoder_attention_head_dim),
            "float16",
            _VAEDecoderRopeTable(
                latent_h,
                latent_w,
                config.decoder_num_register_tokens,
                config.decoder_attention_head_dim,
                config.decoder_rope_dim_ratio,
                config.decoder_rope_theta,
                sine=True,
            ),
        )
        self.set_checkpoint_bindings(
            {
                "post_quant_conv.weight": CheckpointBinding("post_quant_conv.weight", absolute=True),
                "post_quant_conv.bias": CheckpointBinding("post_quant_conv.bias", absolute=True),
                "proj_in.weight": CheckpointBinding("decoder.proj_in.weight", absolute=True),
                "proj_in.bias": CheckpointBinding("decoder.proj_in.bias", absolute=True),
                "suffix_tokens": CheckpointBinding(
                    "decoder.register_tokens",
                    (TensorTransform.pad(axis=1, before=0, after=1),),
                    absolute=True,
                ),
            }
        )

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.post_quant_conv(hidden_states)
        x = reshape(transpose(x, (0, 2, 3, 1)), (1, self.patches, self.latent_channels))
        x = self.proj_in(x)
        tokens = concat((x, constant(self.suffix_tokens.value())), dim=1)
        return tokens, self.rope_cos.value(), self.rope_sin.value()


class H3VAEDecoderAttention(nn.Module):
    def __init__(self, config: VAEConfig, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.heads = config.decoder_num_attention_heads
        self.head_dim = config.decoder_attention_head_dim
        dim = config.decoder_hidden_size
        self.to_q = nn.Linear(dim, dim, bias=True, bits=bits)
        self.to_k = nn.Linear(dim, dim, bias=True, bits=bits)
        self.to_v = nn.Linear(dim, dim, bias=True, bits=bits)
        self.to_out = nn.Linear(dim, dim, bias=True, bits=bits)
        self._qk_norm = RMSNorm(self.head_dim, config.decoder_norm_eps)
        self.qk_norm_ones = DerivedConstant(
            f"vae_decode.qk_norm_ones.{self.head_dim}",
            (self.head_dim,),
            "float16",
            _OnesVector(self.head_dim),
        )
        self.attention = FlashAttention(self.heads, is_causal=False, scale=self.head_dim**-0.5)

        perm = _partial_rope_permutation(self.head_dim, config.decoder_rotary_dim)
        qk_weight_layout = (
            TensorTransform("reshape", (self.heads, self.head_dim, dim)),
            TensorTransform.take(axis=1, indices=perm),
            TensorTransform("reshape", (dim, dim)),
        )
        qk_bias_layout = (
            TensorTransform("reshape", (self.heads, self.head_dim)),
            TensorTransform.take(axis=1, indices=perm),
            TensorTransform("reshape", (dim,)),
        )
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", qk_weight_layout),
                "to_q.bias": CheckpointBinding("to_q.bias", qk_bias_layout),
                "to_k.weight": CheckpointBinding("to_k.weight", qk_weight_layout),
                "to_k.bias": CheckpointBinding("to_k.bias", qk_bias_layout),
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "to_out.bias": CheckpointBinding("to_out.0.bias"),
            }
        )

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        ones = self.qk_norm_ones.value()
        query = self._qk_norm(reshape(self.to_q(hidden), (1, self.sequence_length, self.heads, self.head_dim)), ones)
        key = self._qk_norm(reshape(self.to_k(hidden), (1, self.sequence_length, self.heads, self.head_dim)), ones)
        value = transpose(
            reshape(self.to_v(hidden), (1, self.sequence_length, self.heads, self.head_dim)), (0, 2, 1, 3)
        )
        query = transpose(RoPE()(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(RoPE()(key, rope_cos, rope_sin), (0, 2, 1, 3))
        attended = self.attention(query, key, value)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.sequence_length, self.heads * self.head_dim))
        return self.to_out(merged)


class H3VAEDecoderFeedForward(nn.Module):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        dim = config.decoder_hidden_size
        ffn_dim = config.decoder_ffn_dim
        self.up = nn.Linear(dim, ffn_dim, bias=True, bits=bits)
        self.gate = nn.Linear(dim, ffn_dim, bias=True, bits=bits)
        self.down = nn.Linear(ffn_dim, dim, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    "net.0.proj.weight", (TensorTransform.narrow(axis=0, start=0, length=ffn_dim),)
                ),
                "up.bias": CheckpointBinding(
                    "net.0.proj.bias", (TensorTransform.narrow(axis=0, start=0, length=ffn_dim),)
                ),
                "gate.weight": CheckpointBinding(
                    "net.0.proj.weight", (TensorTransform.narrow(axis=0, start=ffn_dim, length=ffn_dim),)
                ),
                "gate.bias": CheckpointBinding(
                    "net.0.proj.bias", (TensorTransform.narrow(axis=0, start=ffn_dim, length=ffn_dim),)
                ),
                "down.weight": CheckpointBinding("net.2.weight"),
                "down.bias": CheckpointBinding("net.2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(self.up(hidden), silu(self.gate(hidden))))


class H3VAEDecoderBlock(nn.Model):
    def __init__(self, config: VAEConfig, sequence_length: int, bits: int) -> None:
        dim = config.decoder_hidden_size
        self.norm1 = nn.RMSNorm(dim, eps=config.decoder_norm_eps)
        self.attn = H3VAEDecoderAttention(config, sequence_length, bits)
        self.scale1 = nn.Parameter((dim,))
        self.norm2 = nn.RMSNorm(dim, eps=config.decoder_norm_eps)
        self.ff = H3VAEDecoderFeedForward(config, bits)
        self.scale2 = nn.Parameter((dim,))

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        hidden = add(hidden, mul(self.attn(self.norm1(hidden), rope_cos, rope_sin), self.scale1.value()))
        return add(hidden, mul(self.ff(self.norm2(hidden)), self.scale2.value()))


class H3VAEDecoderExit(nn.Model):
    def __init__(self, config: VAEConfig, latent_h: int, latent_w: int, bits: int) -> None:
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.patches = latent_h * latent_w
        self.out_channels = config.out_channels
        self.patch_size = config.spatial_compression_ratio
        self.norm_out = nn.LayerNorm(config.decoder_hidden_size, eps=config.decoder_norm_eps)
        out_dim = self.out_channels * self.patch_size * self.patch_size
        if config.decoder_hidden_size % 64 == 0 and out_dim % 32 == 0:
            self.proj_out = nn.Linear(config.decoder_hidden_size, out_dim, bias=True, bits=bits)
        else:
            self.proj_out = nn.Linear(config.decoder_hidden_size, out_dim, bias=True, precision=None)
        self.set_checkpoint_bindings(
            {
                "norm_out.weight": CheckpointBinding("decoder.norm_out.weight", absolute=True),
                "norm_out.bias": CheckpointBinding("decoder.norm_out.bias", absolute=True),
                "proj_out.weight": CheckpointBinding("decoder.proj_out.weight", absolute=True),
                "proj_out.bias": CheckpointBinding("decoder.proj_out.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        projected = Slice(1, 0, self.patches)(self.proj_out(self.norm_out(hidden)))
        unpacked = reshape(
            projected,
            (1, self.latent_h, self.latent_w, self.out_channels, self.patch_size, self.patch_size),
        )
        return reshape(
            transpose(unpacked, (0, 3, 1, 4, 2, 5)),
            (1, self.out_channels, self.latent_h * self.patch_size, self.latent_w * self.patch_size),
        )


def build_vae_encode(
    config: VAEConfig,
    *,
    tile_size: int = 256,
    bits: int = 8,
    name: str | None = None,
) -> ComponentGraph:
    ratio = config.spatial_compression_ratio
    if tile_size <= 0 or tile_size % ratio:
        raise ValueError(f"VAE tile_size must be a positive multiple of {ratio}")
    latent_size = tile_size // ratio
    builder = GraphBuilder(bits)
    inputs = {"hidden_states": tir.TensorSpec((1, config.in_channels, tile_size, tile_size), "float16")}
    outputs = {"moments": tir.TensorSpec((1, 2 * config.latent_channels, latent_size, latent_size), "float16")}
    stage = builder.stage(H3VAEEncodeGraph(config, bits))
    graph = tir.GraphBuilder(inputs)
    (hidden_states,) = graph.inputs
    moments = graph.call(stage, hidden_states, outputs=1)
    return builder.finish(
        name or f"minimax_h3_image_vae_encode_tile{tile_size}",
        "vae_encode",
        graph.build({"moments": moments}),
        inputs,
        outputs,
    )


def build_vae_decode(
    config: VAEConfig,
    *,
    tile_size: int = 256,
    bits: int = 8,
    name: str | None = None,
) -> ComponentGraph:
    ratio = config.spatial_compression_ratio
    if tile_size <= 0 or tile_size % ratio:
        raise ValueError(f"VAE tile_size must be a positive multiple of {ratio}")
    latent_size = tile_size // ratio
    seq_len = latent_size * latent_size + config.decoder_num_register_tokens + 1
    builder = GraphBuilder(bits)
    inputs = {"hidden_states": tir.TensorSpec((1, config.latent_channels, latent_size, latent_size), "float16")}
    outputs = {"sample": tir.TensorSpec((1, config.out_channels, tile_size, tile_size), "float16")}
    entry_stage = builder.stage(H3VAEDecoderEntry(config, latent_size, latent_size, bits))
    block_stage = builder.stage(
        H3VAEDecoderBlock(config, seq_len, bits),
        prefix="decoder.transformer_blocks",
        indices=range(config.decoder_num_layers),
    )
    exit_stage = builder.stage(H3VAEDecoderExit(config, latent_size, latent_size, bits))

    graph = tir.GraphBuilder(inputs)
    (hidden_states,) = graph.inputs
    tokens, rope_cos, rope_sin = graph.call(entry_stage, hidden_states, outputs=3)
    with graph.loop(config.decoder_num_layers):
        tokens = graph.call(block_stage, tokens, rope_cos, rope_sin, outputs=(tokens,))
    sample = graph.call(exit_stage, tokens, outputs=1)
    return builder.finish(
        name or f"minimax_h3_image_vae_decode_tile{tile_size}",
        "vae_decode",
        graph.build({"sample": sample}),
        inputs,
        outputs,
    )
