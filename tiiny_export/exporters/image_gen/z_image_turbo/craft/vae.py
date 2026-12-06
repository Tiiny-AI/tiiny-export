"""Decoder-only AutoencoderKL graph, preserving ONNX's NCHW interface and SSFP convolutions."""

from __future__ import annotations

from dataclasses import dataclass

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
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class VAEConfig:
    latent_channels: int = 16
    out_channels: int = 3
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32

    @classmethod
    def from_dict(cls, config: dict) -> VAEConfig:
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

    def __post_init__(self):
        if not self.block_out_channels or min(self.block_out_channels) <= 0 or self.layers_per_block < 1:
            raise ValueError("VAE channels and residual layer counts must be positive")
        if self.norm_num_groups < 1 or any(size % self.norm_num_groups for size in self.block_out_channels):
            raise ValueError("VAE channels must be divisible by norm_num_groups")
        if any(size % 64 for size in self.block_out_channels):
            raise ValueError("VAE internal channels must be multiples of 64")
        if self.latent_channels != 16 or self.out_channels != 3:
            raise ValueError("only Turbo's 16-channel latent/RGB decoder is supported")


class DecoderResnet(nn.Module):
    def __init__(self, inputs: int, outputs: int, groups: int, bits: int):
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
    def __init__(self, channels: int, groups: int, bits: int):
        self.channels = channels
        self.group_norm = nn.GroupNorm(groups, channels, eps=1e-6)
        self.to_q = nn.Linear(channels, channels, bits=bits)
        self.to_k = nn.Linear(channels, channels, bits=bits)
        self.to_v = nn.Linear(channels, channels, bits=bits)
        self.to_out = nn.Linear(channels, channels, bits=bits)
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
    def __init__(self, config: VAEConfig, bits: int):
        channels = config.block_out_channels[-1]
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.conv_in = nn.Conv2d(config.latent_channels, channels, 3, padding=1, precision=precision)
        self.mid_resnet0 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attention = DecoderAttention(channels, config.norm_num_groups, bits)
        self.mid_resnet1 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        prefixes = {
            "mid_resnet0": "mid_block.resnets.0",
            "mid_attention": "mid_block.attentions.0",
            "mid_resnet1": "mid_block.resnets.1",
        }
        self.up_names = []
        for block, outputs in enumerate(reversed(config.block_out_channels)):
            names = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{block}_res_{layer}"
                setattr(self, name, DecoderResnet(channels, outputs, config.norm_num_groups, bits))
                prefixes[name] = f"up_blocks.{block}.resnets.{layer}"
                names.append(name)
                channels = outputs
            upsample = None
            if block < len(config.block_out_channels) - 1:
                upsample = f"up_{block}_conv"
                setattr(self, upsample, nn.Conv2d(channels, channels, 3, padding=1, precision=precision))
                prefixes[upsample] = f"up_blocks.{block}.upsamplers.0.conv"
            self.up_names.append((tuple(names), upsample))
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        bindings = {}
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
        for names, upsample in self.up_names:
            for name in names:
                hidden = getattr(self, name)(hidden)
            if upsample is not None:
                height, width = shape(hidden)[-2:]
                hidden = getattr(self, upsample)(Resize2d(size=(height * 2, width * 2), mode="nearest")(hidden))
        return self.conv_out(silu(self.conv_norm_out(hidden)))


def build_vae(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
    height, width = tile_size
    scale = 2 ** (len(config.block_out_channels) - 1)
    if min(height, width) <= 0 or height % (2 * scale) or width % (2 * scale):
        raise ValueError("VAE tile dimensions must be positive multiples of twice the decoder scale")
    builder = GraphBuilder(bits)
    decoder = builder.stage(VAEDecoder(config, bits), "decoder")
    latent = tir.TensorSpec((1, config.latent_channels, height // scale, width // scale))
    inputs = {"latent_sample": latent}
    graph = tir.GraphBuilder(inputs)
    (latent_sample,) = graph.inputs
    program = graph.build({"sample": graph.call(decoder, latent_sample, outputs=1)})

    return builder.finish(
        f"vae_{height}x{width}",
        "vae",
        program,
        inputs,
        {"sample": tir.TensorSpec((1, config.out_channels, height, width))},
    )
