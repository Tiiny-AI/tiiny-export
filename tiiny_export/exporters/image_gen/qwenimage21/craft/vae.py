"""Single-frame VAE computation; temporal shortcuts keep their image specialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    FlashAttention,
    QuantizationPolicy,
    Resize2d,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    clip,
    mul,
    nn,
    pad,
    reshape,
    silu,
    slice_tensor,
    stack,
    sub,
    transpose,
)

from tiiny_export.exporters.common.craft.graph import GraphBuilder


def _conv_precision(bits: int) -> QuantizationPolicy:
    return QuantizationPolicy(weights=WeightQuantization(bits=bits))


@dataclass(frozen=True)
class VAEConfig:
    base_dim: int = 96
    decoder_base_dim: int = 144
    z_dim: int = 64
    dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8)
    num_res_blocks: int = 2
    temperal_downsample: tuple[bool, ...] = (False, True, True, True)
    in_channels: int = 4
    out_channels: int = 4
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VAEConfig:
        if not data.get("is_residual", True) or data.get("attn_scales", []):
            raise ValueError("only the residual single-frame Qwen-Image 2.1 VAE is described")
        values = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        for name in ("dim_mult", "temperal_downsample", "latents_mean", "latents_std"):
            if name in values:
                values[name] = tuple(values[name])
        result = cls(**values)
        if len(result.dim_mult) != 5 or len(result.temperal_downsample) != 4:
            raise ValueError("VAE must have four spatial downsampling levels")
        if len(result.latents_mean) != result.z_dim or len(result.latents_std) != result.z_dim:
            raise ValueError("VAE channel normalization must cover every latent channel")
        if not all(np.isfinite(x) for x in (*result.latents_mean, *result.latents_std)) or min(result.latents_std) <= 0:
            raise ValueError("VAE normalization must be finite with positive standard deviations")
        return result


@dataclass(frozen=True)
class ChannelTable:
    values: tuple[float, ...]

    def build(self) -> np.ndarray:
        return np.asarray(self.values, np.float16).reshape(1, len(self.values), 1, 1)


class VAENorm(nn.Module):
    def __init__(self, channels: int) -> None:
        self.norm = nn.RMSNorm(channels, eps=1e-24 / channels)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(
                    "gamma",
                    (TensorTransform("reshape", (channels,)),),
                )
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return transpose(self.norm(transpose(hidden, (0, 2, 3, 1))), (0, 3, 1, 2))


class Residual(nn.Module):
    def __init__(self, source: int, target: int, bits: int) -> None:
        self.norm1 = VAENorm(source)
        self.norm2 = VAENorm(target)
        precision = _conv_precision(bits)
        self.conv1 = nn.Conv2d(source, target, 3, padding=1, precision=precision)
        self.conv2 = nn.Conv2d(target, target, 3, padding=1, precision=precision)
        self.conv_shortcut = nn.Conv2d(source, target, 1, precision=precision) if source != target else None

    def forward(self, hidden: Tensor) -> Tensor:
        shortcut = self.conv_shortcut(hidden) if self.conv_shortcut is not None else hidden
        hidden = self.conv1(silu(self.norm1(hidden)))
        residual = self.conv2(silu(self.norm2(hidden)))
        return add(shortcut, residual)


class VAEAttention(nn.Module):
    def __init__(self, channels: int, size: tuple[int, int], bits: int) -> None:
        self.channels = channels
        self.size = size
        self.norm = VAENorm(channels)
        self.attention = FlashAttention(num_heads=1, is_causal=False)
        precision = _conv_precision(bits)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1, precision=precision)
        self.proj = nn.Conv2d(channels, channels, 1, precision=precision)

    def forward(self, hidden: Tensor) -> Tensor:
        height, width = self.size
        projected = self.to_qkv(self.norm(hidden))
        qkv = transpose(reshape(projected, (1, 1, 3 * self.channels, height * width)), (0, 1, 3, 2))
        q = slice_tensor(qkv, -1, 0, self.channels)
        k = slice_tensor(qkv, -1, self.channels, 2 * self.channels)
        v = slice_tensor(qkv, -1, 2 * self.channels, 3 * self.channels)
        attended = self.attention(q, k, v)
        result = reshape(transpose(attended, (0, 1, 3, 2)), (1, self.channels, height, width))
        return add(hidden, self.proj(result))


class Mid(nn.Module):
    def __init__(self, channels: int, size: tuple[int, int], bits: int) -> None:
        self.resnets = nn.ModuleList((Residual(channels, channels, bits), Residual(channels, channels, bits)))
        self.attentions = nn.ModuleList((VAEAttention(channels, size, bits),))

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.resnets[0](hidden)
        hidden = self.attentions[0](hidden)
        return self.resnets[1](hidden)


class Resample(nn.Module):
    def __init__(self, channels: int, size: tuple[int, int], bits: int, *, up: bool) -> None:
        self.up = up
        self.size = size
        self.resize = Resize2d((2 * size[0], 2 * size[1])) if up else None
        # Leading empty module preserves upstream `resample.1.*` checkpoint indexing.
        self.resample = nn.ModuleList(
            (
                nn.Module(),
                nn.Conv2d(
                    channels,
                    channels,
                    3,
                    stride=1 if up else 2,
                    padding=1 if up else 0,
                    precision=_conv_precision(bits),
                ),
            )
        )

    def forward(self, hidden: Tensor) -> Tensor:
        if self.resize is not None:
            hidden = self.resize(hidden)
        else:
            # The original downsample pads only the right and bottom spatial edges.
            hidden = pad(hidden, (0, 1, 0, 1))
        return self.resample[1](hidden)


class Down(nn.Module):
    def __init__(
        self,
        source: int,
        target: int,
        size: tuple[int, int],
        config: VAEConfig,
        bits: int,
        *,
        temporal: bool,
        spatial: bool,
    ) -> None:
        self.source = source
        self.target = target
        self.size = size
        self.temporal = temporal
        self.spatial = spatial
        self.avg_pool = nn.AvgPool2d(2, stride=2) if spatial else None
        self.resnets = nn.ModuleList(
            tuple(Residual(source if index == 0 else target, target, bits) for index in range(config.num_res_blocks))
        )
        self.downsampler = Resample(target, size, bits, up=False) if spatial else None

    def forward(self, hidden: Tensor) -> Tensor:
        shortcut = self.avg_pool(hidden) if self.avg_pool is not None else hidden
        if self.temporal:
            shortcut = reshape(
                stack((mul(shortcut, 0), shortcut), dim=2),
                (1, self.target, self.size[0] // 2, self.size[1] // 2),
            )
        for resnet in self.resnets:
            hidden = resnet(hidden)
        if self.downsampler is not None:
            hidden = self.downsampler(hidden)
        return add(hidden, shortcut)


class Up(nn.Module):
    def __init__(
        self,
        source: int,
        target: int,
        size: tuple[int, int],
        config: VAEConfig,
        bits: int,
        *,
        temporal: bool,
        spatial: bool,
    ) -> None:
        self.source = source
        self.target = target
        self.size = size
        self.temporal = temporal
        self.spatial = spatial
        self.resize = Resize2d((2 * size[0], 2 * size[1])) if spatial else None
        self.resnets = nn.ModuleList(
            tuple(
                Residual(source if index == 0 else target, target, bits) for index in range(config.num_res_blocks + 1)
            )
        )
        self.upsampler = Resample(target, size, bits, up=True) if spatial else None

    def forward(self, hidden: Tensor) -> Tensor:
        shortcut = hidden
        if self.resize is not None:
            height, width = self.size
            if self.source == 2 * self.target:
                if self.temporal:
                    shortcut = slice_tensor(shortcut, 1, 1, None, 2)
                else:
                    shortcut = reshape(shortcut, (1, self.target, 2, height, width))
                    shortcut = transpose(shortcut, (0, 1, 3, 2, 4))
                    shortcut = reshape(shortcut, (1, self.target, 2 * height, width))
            shortcut = self.resize(shortcut)
        for resnet in self.resnets:
            hidden = resnet(hidden)
        if self.upsampler is not None:
            hidden = self.upsampler(hidden)
        return add(hidden, shortcut) if self.spatial else hidden


class Encoder(nn.Module):
    def __init__(self, config: VAEConfig, tile: tuple[int, int], bits: int) -> None:
        dimensions = [config.base_dim * multiplier for multiplier in (1, *config.dim_mult)]
        precision = _conv_precision(bits)
        self.conv_in = nn.Conv2d(config.in_channels, dimensions[0], 3, padding=1, precision=precision)
        blocks = []
        size = tile
        for index, (source, target) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            spatial = index < len(config.dim_mult) - 1
            blocks.append(
                Down(
                    source,
                    target,
                    size,
                    config,
                    bits,
                    temporal=config.temperal_downsample[index] if spatial else False,
                    spatial=spatial,
                )
            )
            if spatial:
                size = (size[0] // 2, size[1] // 2)
        self.down_blocks = nn.ModuleList(tuple(blocks))
        self.mid_block = Mid(dimensions[-1], size, bits)
        self.norm_out = VAENorm(dimensions[-1])
        self.conv_out = nn.Conv2d(dimensions[-1], 2 * config.z_dim, 3, padding=1, precision=precision)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.conv_in(hidden)
        for block in self.down_blocks:
            hidden = block(hidden)
        hidden = self.mid_block(hidden)
        return self.conv_out(silu(self.norm_out(hidden)))


class Decoder(nn.Module):
    def __init__(self, config: VAEConfig, tile: tuple[int, int], bits: int) -> None:
        dimensions = [
            config.decoder_base_dim * multiplier for multiplier in (config.dim_mult[-1], *config.dim_mult[::-1])
        ]
        precision = _conv_precision(bits)
        self.conv_in = nn.Conv2d(config.z_dim, dimensions[0], 3, padding=1, precision=precision)
        size = (tile[0] // 16, tile[1] // 16)
        self.mid_block = Mid(dimensions[0], size, bits)
        blocks = []
        temporal = tuple(reversed(config.temperal_downsample))
        for index, (source, target) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            spatial = index < len(config.dim_mult) - 1
            blocks.append(
                Up(source, target, size, config, bits, temporal=temporal[index] if spatial else False, spatial=spatial)
            )
            if spatial:
                size = (2 * size[0], 2 * size[1])
        self.up_blocks = nn.ModuleList(tuple(blocks))
        self.norm_out = VAENorm(dimensions[-1])
        self.conv_out = nn.Conv2d(dimensions[-1], config.out_channels, 3, padding=1, precision=precision)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.mid_block(self.conv_in(hidden))
        for block in self.up_blocks:
            hidden = block(hidden)
        return self.conv_out(silu(self.norm_out(hidden)))


class VAEEncoder(nn.Model):
    def __init__(self, config: VAEConfig, tile: tuple[int, int], bits: int) -> None:
        self.channels = config.z_dim
        self.encoder = Encoder(config, tile, bits)
        self.quant_conv = nn.Conv2d(2 * config.z_dim, 2 * config.z_dim, 1, precision=_conv_precision(bits))
        self.mean = DerivedConstant("vae.mean", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_mean))
        inverse = tuple(1 / x for x in config.latents_std)
        self.inv_std = DerivedConstant("vae.inv_std", (1, config.z_dim, 1, 1), "float16", ChannelTable(inverse))

    def forward(self, image: Tensor) -> Tensor:
        hidden = self.quant_conv(self.encoder(image))
        mean_channels = slice_tensor(hidden, 1, 0, self.channels)
        return mul(sub(mean_channels, self.mean.value()), self.inv_std.value())


class VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile: tuple[int, int], bits: int) -> None:
        self.shape = (1, config.z_dim, tile[0] // 16, tile[1] // 16)
        self.decoder = Decoder(config, tile, bits)
        self.post_quant_conv = nn.Conv2d(config.z_dim, config.z_dim, 1, precision=_conv_precision(bits))
        self.mean = DerivedConstant("vae.mean", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_mean))
        self.std = DerivedConstant("vae.std", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_std))

    def forward(self, latent: Tensor) -> Tensor:
        hidden = add(mul(reshape(latent, self.shape), self.std.value()), self.mean.value())
        decoded = self.decoder(self.post_quant_conv(hidden))
        return clip(decoded, -1, 1)


def compose_vae_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    image: tir.TensorHandle,
    tile: tuple[int, int],
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile VAE encoder stage."""
    encode = builder.stage(VAEEncoder(config, tile, bits), "vae")
    return graph.call(encode, image, outputs=1)


def compose_vae_decoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    latent_sample: tir.TensorHandle,
    tile: tuple[int, int],
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile VAE decoder stage."""
    decode = builder.stage(VAEDecoder(config, tile, bits), "vae")
    return graph.call(decode, latent_sample, outputs=1)
