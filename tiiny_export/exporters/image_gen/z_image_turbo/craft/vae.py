"""Decoder-only AutoencoderKL graph, preserving ONNX's NCHW interface and SSFP convolutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    QuantizationPolicy,
    Resize2d,
    Tensor,
    WeightQuantization,
    add,
    matmul,
    mul,
    nn,
    reshape,
    shape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class VAEConfig:
    latent_channels: int = 16
    out_channels: int = 3
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> VAEConfig:
        if config.get("act_fn", "silu") != "silu" or not config.get("mid_block_add_attention", True):
            raise ValueError("Turbo VAE requires SiLU and mid-block attention")
        if config.get("use_post_quant_conv", False):
            raise ValueError("post-quant convolution must stay outside the decoder-only interface")
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "block_out_channels" in values:
            values["block_out_channels"] = tuple(values["block_out_channels"])
        blocks = config.get("up_block_types", ["UpDecoderBlock2D"] * len(values.get("block_out_channels", (0,) * 4)))
        if any(block != "UpDecoderBlock2D" for block in blocks):
            raise ValueError("only UpDecoderBlock2D is supported")
        return cls(**values)

    def __post_init__(self) -> None:
        if not self.block_out_channels or min(self.block_out_channels) <= 0 or self.layers_per_block < 1:
            raise ValueError("VAE channels and residual layer counts must be positive")
        if self.norm_num_groups < 1 or any(size % self.norm_num_groups for size in self.block_out_channels):
            raise ValueError("VAE channels must be divisible by norm_num_groups")
        if any(size % 64 for size in self.block_out_channels):
            raise ValueError("VAE internal channels must be multiples of 64")
        if self.latent_channels != 16 or self.out_channels != 3:
            raise ValueError("only Turbo's 16-channel latent/RGB decoder is supported")


class DecoderResnet(nn.Module):
    def __init__(self, inputs: int, outputs: int, groups: int, bits: int) -> None:
        self.norm1 = nn.GroupNorm(groups, inputs, eps=1e-6)
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, precision=precision)
        self.norm2 = nn.GroupNorm(groups, outputs, eps=1e-6)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, precision=precision)
        self.conv_shortcut = nn.Conv2d(inputs, outputs, 1, precision=precision) if inputs != outputs else None

    def forward(self, hidden: Tensor) -> Tensor:
        residual = hidden if self.conv_shortcut is None else self.conv_shortcut(hidden)
        hidden = self.conv1(silu(self.norm1(hidden)))
        return add(residual, self.conv2(silu(self.norm2(hidden))))


class DecoderAttention(nn.Module):
    def __init__(self, channels: int, groups: int, bits: int) -> None:
        self.channels = channels
        self.group_norm = nn.GroupNorm(groups, channels, eps=1e-6)
        self.to_q = nn.Linear(channels, channels, bits=bits)
        self.to_k = nn.Linear(channels, channels, bits=bits)
        self.to_v = nn.Linear(channels, channels, bits=bits)
        self.to_out = nn.Linear(channels, channels, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {"to_out.weight": CheckpointBinding("to_out.0.weight"), "to_out.bias": CheckpointBinding("to_out.0.bias")}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        batch, channels, height, width = shape(hidden)
        normalized = reshape(transpose(self.group_norm(hidden), (0, 2, 3, 1)), (batch, height * width, channels))
        query = mul(reshape(self.to_q(normalized), (batch, 1, height * width, channels)), channels**-0.25)
        key = mul(
            transpose(reshape(self.to_k(normalized), (batch, 1, height * width, channels)), (0, 1, 3, 2)),
            channels**-0.25,
        )
        value = reshape(self.to_v(normalized), (batch, 1, height * width, channels))
        probabilities = softmax(matmul(query, key, precision=HMFP(8, 8)), dim=-1)
        attended = reshape(matmul(probabilities, value, precision=HMFP(8, 8)), (batch, height * width, channels))
        projected = transpose(reshape(self.to_out(attended), (batch, height, width, channels)), (0, 3, 1, 2))
        return add(hidden, projected)


class VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        channels = config.block_out_channels[-1]
        scale = 2 ** (len(config.block_out_channels) - 1)
        spatial_h = tile_size[0] // scale
        spatial_w = tile_size[1] // scale
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.conv_in = nn.Conv2d(config.latent_channels, channels, 3, padding=1, precision=precision)
        self.mid_resnet0 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attention = DecoderAttention(channels, config.norm_num_groups, bits)
        self.mid_resnet1 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        prefixes: dict[str, str] = {
            "mid_resnet0": "mid_block.resnets.0",
            "mid_attention": "mid_block.attentions.0",
            "mid_resnet1": "mid_block.resnets.1",
        }
        up_stages: list[tuple[tuple[DecoderResnet, ...], Resize2d | None, nn.Conv2d | None]] = []
        for block, outputs in enumerate(reversed(config.block_out_channels)):
            resnets: list[DecoderResnet] = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{block}_res_{layer}"
                resnet = DecoderResnet(channels, outputs, config.norm_num_groups, bits)
                setattr(self, name, resnet)
                prefixes[name] = f"up_blocks.{block}.resnets.{layer}"
                resnets.append(resnet)
                channels = outputs
            resize: Resize2d | None = None
            upsample_conv: nn.Conv2d | None = None
            if block < len(config.block_out_channels) - 1:
                spatial_h *= 2
                spatial_w *= 2
                resize = Resize2d(size=(spatial_h, spatial_w), mode="nearest")
                upsample_name = f"up_{block}_conv"
                upsample_conv = nn.Conv2d(channels, channels, 3, padding=1, precision=precision)
                setattr(self, upsample_name, upsample_conv)
                prefixes[upsample_name] = f"up_blocks.{block}.upsamplers.0.conv"
            up_stages.append((tuple(resnets), resize, upsample_conv))
        # Underscore prefix excludes container tuple from Module.named_parameters().
        self._up_stages = tuple(up_stages)
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        self._configure_bindings(prefixes)

    def _configure_bindings(self, prefixes: dict[str, str]) -> None:
        bindings: dict[str, CheckpointBinding] = {}
        attention_outputs = {"to_out.weight": "to_out.0.weight", "to_out.bias": "to_out.0.bias"}
        for name, prefix in prefixes.items():
            for parameter in getattr(self, name).named_parameters():
                source = (
                    attention_outputs.get(parameter.name, parameter.name) if name == "mid_attention" else parameter.name
                )
                bindings[f"{name}.{parameter.name}"] = CheckpointBinding(f"{prefix}.{source}")
        self.set_checkpoint_bindings(bindings)

    def forward(self, latent_sample: Tensor) -> Tensor:
        hidden = self.mid_resnet0(self.conv_in(latent_sample))
        hidden = self.mid_resnet1(self.mid_attention(hidden))
        for resnets, resize, upsample_conv in self._up_stages:
            for resnet in resnets:
                hidden = resnet(hidden)
            if resize is not None and upsample_conv is not None:
                hidden = upsample_conv(resize(hidden))
        return self.conv_out(silu(self.conv_norm_out(hidden)))


def compose_vae(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    latent_sample: tir.TensorHandle,
    tile_size: tuple[int, int],
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile VAE decoder stage."""
    decoder = builder.stage(VAEDecoder(config, tile_size, bits), "decoder")
    return graph.call(decoder, latent_sample, outputs=1)
