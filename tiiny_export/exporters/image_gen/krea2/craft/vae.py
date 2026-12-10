"""Single-frame AutoencoderKLQwenImage decoder for Krea 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    QuantizationPolicy,
    Resize2d,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    clip,
    matmul,
    mul,
    nn,
    reshape,
    shape,
    silu,
    slice_tensor,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class VAEConfig:
    base_dim: int = 96
    z_dim: int = 16
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    input_channels: int = 3
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> VAEConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        for name in ("dim_mult", "latents_mean", "latents_std"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)

    def __post_init__(self) -> None:
        if len(self.dim_mult) != 4 or self.num_res_blocks < 1:
            raise ValueError("Krea 2 VAE expects 4 spatial stages")
        if len(self.latents_mean) != self.z_dim or len(self.latents_std) != self.z_dim:
            raise ValueError("VAE latents_mean and latents_std must match z_dim")


@dataclass(frozen=True)
class ChannelTable:
    values: tuple[float, ...]

    def build(self) -> np.ndarray:
        return np.asarray(self.values, np.float16).reshape(1, len(self.values), 1, 1)


def _causal3d_to_2d(out_c: int, in_c: int, k: int) -> tuple[TensorTransform, ...]:
    if k == 1:
        return (TensorTransform("reshape", (out_c, in_c, 1, 1)),)
    return (
        TensorTransform.narrow(axis=2, start=k - 1, length=1),
        TensorTransform("reshape", (out_c, in_c, k, k)),
    )


class ChannelRMSNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        self.norm = nn.RMSNorm(channels, eps=1e-12)
        self.set_checkpoint_bindings(
            {"norm.weight": CheckpointBinding("gamma", (TensorTransform("reshape", (channels,)),))}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return transpose(self.norm(transpose(hidden, (0, 2, 3, 1))), (0, 3, 1, 2))


class DecoderResnet(nn.Module):
    def __init__(self, in_c: int, out_c: int, bits: int) -> None:
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.norm1 = ChannelRMSNorm(in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, precision=precision)
        self.norm2 = ChannelRMSNorm(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, precision=precision)
        self.conv_shortcut = nn.Conv2d(in_c, out_c, 1, precision=precision) if in_c != out_c else None
        self._configure_bindings(in_c, out_c)

    def _configure_bindings(self, in_c: int, out_c: int) -> None:
        bindings: dict[str, CheckpointBinding] = {
            "conv1.weight": CheckpointBinding("conv1.weight", _causal3d_to_2d(out_c, in_c, 3)),
            "conv2.weight": CheckpointBinding("conv2.weight", _causal3d_to_2d(out_c, out_c, 3)),
        }
        if self.conv_shortcut is not None:
            bindings["conv_shortcut.weight"] = CheckpointBinding(
                "conv_shortcut.weight", _causal3d_to_2d(out_c, in_c, 1)
            )
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor) -> Tensor:
        shortcut = hidden if self.conv_shortcut is None else self.conv_shortcut(hidden)
        x = self.conv1(silu(self.norm1(hidden)))
        return add(shortcut, self.conv2(silu(self.norm2(x))))


class DecoderAttention(nn.Module):
    def __init__(self, channels: int, bits: int) -> None:
        self.channels = channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.norm = ChannelRMSNorm(channels)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1, precision=precision)
        self.proj = nn.Conv2d(channels, channels, 1, precision=precision)

    def forward(self, hidden: Tensor) -> Tensor:
        b, c, h, w = shape(hidden)
        qkv = transpose(reshape(self.to_qkv(self.norm(hidden)), (b, 1, 3 * c, h * w)), (0, 1, 3, 2))
        q = mul(slice_tensor(qkv, -1, 0, c), c**-0.25)
        k = mul(transpose(slice_tensor(qkv, -1, c, 2 * c), (0, 1, 3, 2)), c**-0.25)
        v = slice_tensor(qkv, -1, 2 * c, 3 * c)
        probs = softmax(matmul(q, k, precision=HMFP(8, 8)), dim=-1)
        attended = reshape(transpose(matmul(probs, v, precision=HMFP(8, 8)), (0, 1, 3, 2)), (b, c, h, w))
        return add(hidden, self.proj(attended))


class MidBlock(nn.Module):
    def __init__(self, channels: int, bits: int) -> None:
        self.resnets = nn.ModuleList((DecoderResnet(channels, channels, bits), DecoderResnet(channels, channels, bits)))
        self.attentions = nn.ModuleList((DecoderAttention(channels, bits),))

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.resnets[0](hidden)
        hidden = self.attentions[0](hidden)
        return self.resnets[1](hidden)


class Upsampler(nn.Module):
    def __init__(self, in_c: int, out_c: int, target_size: tuple[int, int], bits: int) -> None:
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.resize = Resize2d(size=target_size, mode="nearest")
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, precision=precision)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding("resample.1.weight"),
                "conv.bias": CheckpointBinding("resample.1.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.conv(self.resize(hidden))


class UpBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        num_res_blocks: int,
        target_size: tuple[int, int] | None,
        bits: int,
    ) -> None:
        resnets = tuple(
            DecoderResnet(in_c if layer == 0 else out_c, out_c, bits) for layer in range(num_res_blocks + 1)
        )
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = (
            nn.ModuleList((Upsampler(out_c, out_c // 2, target_size, bits),))
            if target_size is not None
            else None
        )

    def forward(self, hidden: Tensor) -> Tensor:
        for resnet in self.resnets:
            hidden = resnet(hidden)
        if self.upsamplers is not None:
            hidden = self.upsamplers[0](hidden)
        return hidden


class Decoder(nn.Module):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        dims = [config.base_dim * u for u in (config.dim_mult[-1], *reversed(config.dim_mult))]
        self.conv_in = nn.Conv2d(config.z_dim, dims[0], 3, padding=1, precision=precision)
        self.mid_block = MidBlock(dims[0], bits)

        scale = 2 ** (len(config.dim_mult) - 1)
        cur_h, cur_w = tile_size[0] // scale, tile_size[1] // scale
        up_blocks: list[UpBlock] = []
        for idx, (in_c, out_c) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            if idx > 0:
                in_c //= 2
            target_size = None
            if idx < len(config.dim_mult) - 1:
                cur_h *= 2
                cur_w *= 2
                target_size = (cur_h, cur_w)
            up_blocks.append(UpBlock(in_c, out_c, config.num_res_blocks, target_size, bits))
        self.up_blocks = nn.ModuleList(tuple(up_blocks))

        final_c = dims[-1]
        self.norm_out = ChannelRMSNorm(final_c)
        self.conv_out = nn.Conv2d(final_c, config.input_channels, 3, padding=1, precision=precision)
        self._configure_bindings(config, dims[0], final_c)

    def _configure_bindings(self, config: VAEConfig, first_c: int, final_c: int) -> None:
        self.set_checkpoint_bindings(
            {
                "conv_in.weight": CheckpointBinding("conv_in.weight", _causal3d_to_2d(first_c, config.z_dim, 3)),
                "conv_out.weight": CheckpointBinding(
                    "conv_out.weight", _causal3d_to_2d(config.input_channels, final_c, 3)
                ),
            }
        )

    def forward(self, latents: Tensor) -> Tensor:
        hidden = self.mid_block(self.conv_in(latents))
        for block in self.up_blocks:
            hidden = block(hidden)
        return self.conv_out(silu(self.norm_out(hidden)))


class Krea2VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        self.latents_mean = DerivedConstant(
            "vae.latents_mean", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_mean)
        )
        self.latents_std = DerivedConstant(
            "vae.latents_std", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_std)
        )
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.post_quant_conv = nn.Conv2d(config.z_dim, config.z_dim, 1, precision=precision)
        self.decoder = Decoder(config, tile_size, bits)
        self._configure_bindings(config.z_dim)

    def _configure_bindings(self, z_dim: int) -> None:
        self.set_checkpoint_bindings(
            {
                "post_quant_conv.weight": CheckpointBinding(
                    "post_quant_conv.weight", _causal3d_to_2d(z_dim, z_dim, 1)
                )
            }
        )

    def forward(self, latent_sample: Tensor) -> Tensor:
        b, c, _, h, w = shape(latent_sample)
        latents = reshape(latent_sample, (b, c, h, w))
        latents = add(mul(latents, self.latents_std.value()), self.latents_mean.value())
        image = self.decoder(self.post_quant_conv(latents))
        return clip(image, -1.0, 1.0)


def compose_vae(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    latent_sample: tir.TensorHandle,
    tile_size: tuple[int, int],
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile Krea 2 VAE decoder stage."""
    decode = builder.stage(Krea2VAEDecoder(config, tile_size, bits))
    return graph.call(decode, latent_sample, outputs=1)
