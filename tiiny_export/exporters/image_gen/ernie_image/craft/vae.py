"""AutoencoderKLFlux2 decoder for ERNIE Image with BN unnorm and 2x2 unpatchify."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DepthToSpace,
    QuantizationPolicy,
    Resize2d,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    matmul,
    mul,
    nn,
    reshape,
    shape,
    silu,
    softmax,
    sqrt,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class VAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 32
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32
    batch_norm_eps: float = 1e-5
    patch_size: tuple[int, int] = (2, 2)
    use_post_quant_conv: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> VAEConfig:
        if config.get("act_fn", "silu") != "silu" or not config.get("mid_block_add_attention", True):
            raise ValueError("ERNIE Image VAE requires SiLU and mid-block attention")
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "block_out_channels" in values:
            values["block_out_channels"] = tuple(int(v) for v in values["block_out_channels"])
        if "patch_size" in values:
            values["patch_size"] = tuple(int(v) for v in values["patch_size"])
        # ErnieImageVAEDecoder uses 1e-5 for BN unnorm variance epsilon.
        values["batch_norm_eps"] = 1e-5
        return cls(**values)

    def __post_init__(self) -> None:
        if not self.block_out_channels or min(self.block_out_channels) <= 0 or self.layers_per_block < 1:
            raise ValueError("VAE channels and residual layer counts must be positive")
        if self.norm_num_groups < 1 or any(size % self.norm_num_groups for size in self.block_out_channels):
            raise ValueError("VAE channels must be divisible by norm_num_groups")
        if self.patch_size != (2, 2):
            raise ValueError("ERNIE Image VAE Craft requires 2x2 latent patching")

    @property
    def packed_latent_channels(self) -> int:
        return self.latent_channels * self.patch_size[0] * self.patch_size[1]

    @property
    def spatial_scale(self) -> int:
        return 2 ** (len(self.block_out_channels) - 1)


class VAEResnet(nn.Module):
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


class VAEAttention(nn.Module):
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


class ErnieVAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, tile_size: tuple[int, int], bits: int) -> None:
        self.batch_norm_eps = config.batch_norm_eps
        packed = config.packed_latent_channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))

        self.bn_mean = nn.Parameter((1, packed, 1, 1))
        self.bn_var = nn.Parameter((1, packed, 1, 1))
        self.unpatchify = DepthToSpace(2, mode="CRD")
        self.post_quant_conv = (
            nn.Conv2d(config.latent_channels, config.latent_channels, 1, precision=precision)
            if config.use_post_quant_conv
            else None
        )

        channels = config.block_out_channels[-1]
        self.conv_in = nn.Conv2d(config.latent_channels, channels, 3, padding=1, precision=precision)
        self.mid_resnet0 = VAEResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attention = VAEAttention(channels, config.norm_num_groups, bits)
        self.mid_resnet1 = VAEResnet(channels, channels, config.norm_num_groups, bits)
        prefixes = {
            "conv_in": "decoder.conv_in",
            "mid_resnet0": "decoder.mid_block.resnets.0",
            "mid_attention": "decoder.mid_block.attentions.0",
            "mid_resnet1": "decoder.mid_block.resnets.1",
        }
        spatial_h = tile_size[0] // config.spatial_scale
        spatial_w = tile_size[1] // config.spatial_scale
        self.up_names: list[tuple[tuple[str, ...], str | None]] = []
        self._up_resizes: dict[str, Resize2d] = {}
        for block, outputs in enumerate(reversed(config.block_out_channels)):
            names = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{block}_res_{layer}"
                setattr(self, name, VAEResnet(channels, outputs, config.norm_num_groups, bits))
                prefixes[name] = f"decoder.up_blocks.{block}.resnets.{layer}"
                names.append(name)
                channels = outputs
            upsample = None
            if block < len(config.block_out_channels) - 1:
                spatial_h *= 2
                spatial_w *= 2
                upsample = f"up_{block}_conv"
                setattr(self, upsample, nn.Conv2d(channels, channels, 3, padding=1, precision=precision))
                self._up_resizes[upsample] = Resize2d(size=(spatial_h, spatial_w), mode="nearest")
                prefixes[upsample] = f"decoder.up_blocks.{block}.upsamplers.0.conv"
            self.up_names.append((tuple(names), upsample))
        self.conv_norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        prefixes["conv_norm_out"] = "decoder.conv_norm_out"
        prefixes["conv_out"] = "decoder.conv_out"
        self._configure_bindings(prefixes, packed)

    def _configure_bindings(self, prefixes: dict[str, str], packed: int) -> None:
        bindings: dict[str, CheckpointBinding] = {
            "bn_mean": CheckpointBinding("bn.running_mean", (TensorTransform("reshape", (1, packed, 1, 1)),)),
            "bn_var": CheckpointBinding("bn.running_var", (TensorTransform("reshape", (1, packed, 1, 1)),)),
        }
        attention_outputs = {"to_out.weight": "to_out.0.weight", "to_out.bias": "to_out.0.bias"}
        for name, prefix in prefixes.items():
            for parameter in getattr(self, name).named_parameters():
                source = (
                    attention_outputs.get(parameter.name, parameter.name) if name == "mid_attention" else parameter.name
                )
                bindings[f"{name}.{parameter.name}"] = CheckpointBinding(f"{prefix}.{source}")
        self.set_checkpoint_bindings(bindings)

    def forward(self, latent_sample: Tensor) -> Tensor:
        std = sqrt(add(self.bn_var.value(), self.batch_norm_eps))
        latents = add(mul(latent_sample, std), self.bn_mean.value())
        latents = self.unpatchify(latents)
        if self.post_quant_conv is not None:
            latents = self.post_quant_conv(latents)
        hidden = self.mid_resnet0(self.conv_in(latents))
        hidden = self.mid_resnet1(self.mid_attention(hidden))
        for names, upsample in self.up_names:
            for name in names:
                hidden = getattr(self, name)(hidden)
            if upsample is not None:
                hidden = getattr(self, upsample)(self._up_resizes[upsample](hidden))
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
    decode = builder.stage(ErnieVAEDecoder(config, tile_size, bits))
    return graph.call(decode, latent_sample, outputs=1)
