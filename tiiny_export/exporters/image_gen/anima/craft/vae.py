"""Single-frame AutoencoderKLQwenImage decoder for Anima."""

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
            raise ValueError("Anima VAE expects 4 spatial stages")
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
        self._configure_bindings(channels)

    def _configure_bindings(self, channels: int) -> None:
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
        projected = self.to_qkv(self.norm(hidden))
        qkv = transpose(reshape(projected, (b, 1, 3 * c, h * w)), (0, 1, 3, 2))
        q = mul(slice_tensor(qkv, -1, 0, c), c**-0.25)
        k = mul(transpose(slice_tensor(qkv, -1, c, 2 * c), (0, 1, 3, 2)), c**-0.25)
        v = slice_tensor(qkv, -1, 2 * c, 3 * c)
        probs = softmax(matmul(q, k, precision=HMFP(8, 8)), dim=-1)
        attended = reshape(transpose(matmul(probs, v, precision=HMFP(8, 8)), (0, 1, 3, 2)), (b, c, h, w))
        return add(hidden, self.proj(attended))


class AnimaVAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        self.z_dim = config.z_dim
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.latents_mean = DerivedConstant(
            "vae.latents_mean", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_mean)
        )
        self.latents_std = DerivedConstant(
            "vae.latents_std", (1, config.z_dim, 1, 1), "float16", ChannelTable(config.latents_std)
        )
        self.post_quant_conv = nn.Conv2d(config.z_dim, config.z_dim, 1, precision=precision)

        dims = [config.base_dim * u for u in (config.dim_mult[-1], *reversed(config.dim_mult))]
        self.conv_in = nn.Conv2d(config.z_dim, dims[0], 3, padding=1, precision=precision)
        self.mid_resnet0 = DecoderResnet(dims[0], dims[0], bits)
        self.mid_attention = DecoderAttention(dims[0], bits)
        self.mid_resnet1 = DecoderResnet(dims[0], dims[0], bits)

        bindings: dict[str, CheckpointBinding] = {
            "post_quant_conv.weight": CheckpointBinding(
                "post_quant_conv.weight", _causal3d_to_2d(config.z_dim, config.z_dim, 1)
            ),
            "conv_in.weight": CheckpointBinding("decoder.conv_in.weight", _causal3d_to_2d(dims[0], config.z_dim, 3)),
            "conv_in.bias": CheckpointBinding("decoder.conv_in.bias"),
        }
        sub_prefixes: dict[str, str] = {
            "mid_resnet0": "decoder.mid_block.resnets.0",
            "mid_attention": "decoder.mid_block.attentions.0",
            "mid_resnet1": "decoder.mid_block.resnets.1",
        }
        scale = 2 ** (len(config.dim_mult) - 1)
        cur_h, cur_w = tile_size[0] // scale, tile_size[1] // scale
        self._up_stages: list[tuple[tuple[DecoderResnet, ...], tuple[Resize2d, nn.Conv2d] | None]] = []
        for idx, (in_c, out_c) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            if idx > 0:
                in_c //= 2
            resnets: list[DecoderResnet] = []
            cur_c = in_c
            for layer in range(config.num_res_blocks + 1):
                name = f"up_{idx}_res_{layer}"
                resnet = DecoderResnet(cur_c, out_c, bits)
                setattr(self, name, resnet)
                sub_prefixes[name] = f"decoder.up_blocks.{idx}.resnets.{layer}"
                resnets.append(resnet)
                cur_c = out_c
            upsampler: tuple[Resize2d, nn.Conv2d] | None = None
            if idx < len(config.dim_mult) - 1:
                upsample = f"up_{idx}_conv"
                cur_h *= 2
                cur_w *= 2
                resize = Resize2d(size=(cur_h, cur_w), mode="nearest")
                conv = nn.Conv2d(out_c, out_c // 2, 3, padding=1, precision=precision)
                setattr(self, upsample, conv)
                bindings[f"{upsample}.weight"] = CheckpointBinding(
                    f"decoder.up_blocks.{idx}.upsamplers.0.resample.1.weight"
                )
                bindings[f"{upsample}.bias"] = CheckpointBinding(
                    f"decoder.up_blocks.{idx}.upsamplers.0.resample.1.bias"
                )
                upsampler = (resize, conv)
            self._up_stages.append((tuple(resnets), upsampler))

        final_c = dims[-1]
        self.norm_out = ChannelRMSNorm(final_c)
        self.conv_out = nn.Conv2d(final_c, config.input_channels, 3, padding=1, precision=precision)
        sub_prefixes["norm_out"] = "decoder.norm_out"
        bindings["conv_out.weight"] = CheckpointBinding(
            "decoder.conv_out.weight", _causal3d_to_2d(config.input_channels, final_c, 3)
        )
        bindings["conv_out.bias"] = CheckpointBinding("decoder.conv_out.bias")
        self._configure_bindings(bindings, sub_prefixes)

    def _configure_bindings(
        self,
        bindings: dict[str, CheckpointBinding],
        sub_prefixes: dict[str, str],
    ) -> None:
        for name, prefix in sub_prefixes.items():
            sub = getattr(self, name)
            for param_name, binding in sub.checkpoint_bindings(namespace=prefix).items():
                bindings[f"{name}.{param_name}"] = binding
        self.set_checkpoint_bindings(bindings)

    def forward(self, latent_sample: Tensor) -> Tensor:
        b, c, _, h, w = shape(latent_sample)
        latents = reshape(latent_sample, (b, c, h, w))
        latents = add(mul(latents, self.latents_std.value()), self.latents_mean.value())
        latents = self.post_quant_conv(latents)
        hidden = self.mid_resnet1(self.mid_attention(self.mid_resnet0(self.conv_in(latents))))
        for resnets, upsampler in self._up_stages:
            for resnet in resnets:
                hidden = resnet(hidden)
            if upsampler is not None:
                resize, conv = upsampler
                hidden = conv(resize(hidden))
        image = self.conv_out(silu(self.norm_out(hidden)))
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
    """Register and wire the single-tile Anima VAE decoder stage."""
    decode = builder.stage(AnimaVAEDecoder(config, tile_size, bits))
    return graph.call(decode, latent_sample, outputs=1)
