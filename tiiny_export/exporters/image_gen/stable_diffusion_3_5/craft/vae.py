"""SD3.5 AutoencoderKL VAE decoder Craft layers and composer."""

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
    scaling_factor: float = 1.5305
    shift_factor: float = 0.0609
    use_post_quant_conv: bool = False

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> VAEConfig:
        if config.get("act_fn", "silu") != "silu" or not config.get("mid_block_add_attention", True):
            raise ValueError("SD3.5 VAE requires SiLU and mid-block attention")
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "block_out_channels" in values:
            values["block_out_channels"] = tuple(values["block_out_channels"])
        if values.get("shift_factor") is None:
            values["shift_factor"] = 0.0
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
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "to_out.bias": CheckpointBinding("to_out.0.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        batch, channels, height, width = shape(hidden)
        tokens = height * width
        normalized = reshape(transpose(self.group_norm(hidden), (0, 2, 3, 1)), (batch, tokens, channels))
        query = mul(reshape(self.to_q(normalized), (batch, 1, tokens, channels)), channels**-0.25)
        key = mul(
            transpose(reshape(self.to_k(normalized), (batch, 1, tokens, channels)), (0, 1, 3, 2)),
            channels**-0.25,
        )
        value = reshape(self.to_v(normalized), (batch, 1, tokens, channels))
        probabilities = softmax(matmul(query, key, precision=HMFP(8, 8)), dim=-1)
        pv_prec = HMFP(8, 8) if tokens % 64 == 0 else None
        attended = reshape(matmul(probabilities, value, precision=pv_prec), (batch, tokens, channels))
        projected = transpose(reshape(self.to_out(attended), (batch, height, width, channels)), (0, 3, 1, 2))
        return add(hidden, projected)


class VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        self.inv_scale = 1.0 / float(config.scaling_factor)
        self.shift = float(config.shift_factor)
        channels = config.block_out_channels[-1]
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.post_quant_conv = (
            nn.Conv2d(config.latent_channels, config.latent_channels, 1, precision=None)
            if config.use_post_quant_conv
            else None
        )
        self.conv_in = nn.Conv2d(config.latent_channels, channels, 3, padding=1, precision=precision)
        self.mid_resnet0 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attention = DecoderAttention(channels, config.norm_num_groups, bits)
        self.mid_resnet1 = DecoderResnet(channels, channels, config.norm_num_groups, bits)
        prefixes = {
            "mid_resnet0": "decoder.mid_block.resnets.0",
            "mid_attention": "decoder.mid_block.attentions.0",
            "mid_resnet1": "decoder.mid_block.resnets.1",
        }
        scale = 2 ** (len(config.block_out_channels) - 1)
        cur_h = tile_size[0] // scale
        cur_w = tile_size[1] // scale
        self.up_names: list[tuple[tuple[str, ...], str | None]] = []
        self.up_resizes: dict[str, Resize2d] = {}
        for block, outputs in enumerate(reversed(config.block_out_channels)):
            names = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{block}_res_{layer}"
                setattr(self, name, DecoderResnet(channels, outputs, config.norm_num_groups, bits))
                prefixes[name] = f"decoder.up_blocks.{block}.resnets.{layer}"
                names.append(name)
                channels = outputs
            upsample = None
            if block < len(config.block_out_channels) - 1:
                cur_h *= 2
                cur_w *= 2
                upsample = f"up_{block}_conv"
                self.up_resizes[upsample] = Resize2d(size=(cur_h, cur_w), mode="nearest")
                setattr(self, upsample, nn.Conv2d(channels, channels, 3, padding=1, precision=precision))
                prefixes[upsample] = f"decoder.up_blocks.{block}.upsamplers.0.conv"
            self.up_names.append((tuple(names), upsample))
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        self._configure_bindings(prefixes)

    def _configure_bindings(self, prefixes: dict[str, str]) -> None:
        bindings = {
            "conv_in.weight": CheckpointBinding("decoder.conv_in.weight"),
            "conv_in.bias": CheckpointBinding("decoder.conv_in.bias"),
            "conv_norm_out.weight": CheckpointBinding("decoder.conv_norm_out.weight"),
            "conv_norm_out.bias": CheckpointBinding("decoder.conv_norm_out.bias"),
            "conv_out.weight": CheckpointBinding("decoder.conv_out.weight"),
            "conv_out.bias": CheckpointBinding("decoder.conv_out.bias"),
        }
        if self.post_quant_conv is not None:
            bindings["post_quant_conv.weight"] = CheckpointBinding("post_quant_conv.weight")
            bindings["post_quant_conv.bias"] = CheckpointBinding("post_quant_conv.bias")
        attention_outputs = {"to_out.weight": "to_out.0.weight", "to_out.bias": "to_out.0.bias"}
        for name, prefix in prefixes.items():
            for parameter in getattr(self, name).named_parameters():
                source = (
                    attention_outputs.get(parameter.name, parameter.name) if name == "mid_attention" else parameter.name
                )
                bindings[f"{name}.{parameter.name}"] = CheckpointBinding(f"{prefix}.{source}")
        self.set_checkpoint_bindings(bindings)

    def forward(self, latent_sample: Tensor) -> Tensor:
        hidden = mul(latent_sample, self.inv_scale)
        if self.shift != 0.0:
            hidden = add(hidden, self.shift)
        if self.post_quant_conv is not None:
            hidden = self.post_quant_conv(hidden)
        hidden = self.mid_resnet0(self.conv_in(hidden))
        hidden = self.mid_resnet1(self.mid_attention(hidden))
        for names, upsample in self.up_names:
            for name in names:
                hidden = getattr(self, name)(hidden)
            if upsample is not None:
                hidden = getattr(self, upsample)(self.up_resizes[upsample](hidden))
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
    """Register and wire the single-tile SD3.5 VAE decoder stage."""
    decoder = builder.stage(VAEDecoder(config, tile_size, bits))
    return graph.call(decoder, latent_sample, outputs=1)
