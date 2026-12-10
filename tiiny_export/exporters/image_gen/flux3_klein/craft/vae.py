"""FLUX 3 AutoEncoder decoder and encoder graphs with BN unnorm/norm and 2x2 unpatchify/patchify."""

from __future__ import annotations

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DepthToSpace,
    QuantizationPolicy,
    Resize2d,
    SpaceToDepth,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    matmul,
    mul,
    nn,
    pad,
    reshape,
    rsqrt,
    shape,
    silu,
    slice_tensor,
    softmax,
    sqrt,
    sub,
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
    batch_norm_eps: float = 1e-4
    patch_size: tuple[int, int] = (2, 2)

    @classmethod
    def from_dict(cls, config: dict) -> VAEConfig:
        values = {
            name: config[name] for name in cls.__dataclass_fields__ if name in config and config[name] is not None
        }
        if "block_out_channels" in values:
            values["block_out_channels"] = tuple(int(v) for v in values["block_out_channels"])
        if "patch_size" in values:
            values["patch_size"] = tuple(int(v) for v in values["patch_size"])
        return cls(**values)

    def __post_init__(self) -> None:
        if not self.block_out_channels or min(self.block_out_channels) <= 0 or self.layers_per_block < 1:
            raise ValueError("FLUX 3 VAE channels and residual layer counts must be positive")
        if self.norm_num_groups < 1 or any(size % self.norm_num_groups for size in self.block_out_channels):
            raise ValueError("FLUX 3 VAE channels must be divisible by norm_num_groups")
        if any(size % 64 for size in self.block_out_channels):
            raise ValueError("FLUX 3 VAE internal channels must be multiples of 64")
        if self.patch_size != (2, 2):
            raise ValueError("FLUX 3 VAE Craft requires 2x2 latent patching")

    @property
    def packed_latent_channels(self) -> int:
        return self.latent_channels * self.patch_size[0] * self.patch_size[1]

    @property
    def spatial_scale(self) -> int:
        return 2 ** (len(self.block_out_channels) - 1)


class Flux3VAEResnet(nn.Module):
    def __init__(self, inputs: int, outputs: int, groups: int, bits: int) -> None:
        self.norm1 = nn.GroupNorm(groups, inputs, eps=1e-6)
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, precision=precision)
        self.norm2 = nn.GroupNorm(groups, outputs, eps=1e-6)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, precision=precision)
        self.nin_shortcut = nn.Conv2d(inputs, outputs, 1, precision=precision) if inputs != outputs else None

    def forward(self, hidden: Tensor) -> Tensor:
        residual = hidden if self.nin_shortcut is None else self.nin_shortcut(hidden)
        hidden = self.conv1(silu(self.norm1(hidden)))
        return add(residual, self.conv2(silu(self.norm2(hidden))))


class Flux3VAEAttention(nn.Module):
    def __init__(self, channels: int, groups: int, bits: int) -> None:
        self.channels = channels
        self.norm = nn.GroupNorm(groups, channels, eps=1e-6)
        self.q = nn.Linear(channels, channels, bits=bits)
        self.k = nn.Linear(channels, channels, bits=bits)
        self.v = nn.Linear(channels, channels, bits=bits)
        self.proj_out = nn.Linear(channels, channels, bits=bits)
        self._configure_bindings(channels)

    def _configure_bindings(self, channels: int) -> None:
        squeeze_1x1 = (TensorTransform("reshape", (channels, channels)),)
        self.set_checkpoint_bindings(
            {
                "q.weight": CheckpointBinding("q.weight", squeeze_1x1),
                "k.weight": CheckpointBinding("k.weight", squeeze_1x1),
                "v.weight": CheckpointBinding("v.weight", squeeze_1x1),
                "proj_out.weight": CheckpointBinding("proj_out.weight", squeeze_1x1),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        batch, channels, height, width = shape(hidden)
        normalized = reshape(transpose(self.norm(hidden), (0, 2, 3, 1)), (batch, height * width, channels))
        query = mul(reshape(self.q(normalized), (batch, 1, height * width, channels)), channels**-0.25)
        key_t = transpose(reshape(self.k(normalized), (batch, 1, height * width, channels)), (0, 1, 3, 2))
        key = mul(key_t, channels**-0.25)
        value = reshape(self.v(normalized), (batch, 1, height * width, channels))
        probabilities = softmax(matmul(query, key, precision=HMFP(8, 8)), dim=-1)
        attended = reshape(matmul(probabilities, value, precision=HMFP(8, 8)), (batch, height * width, channels))
        projected = transpose(reshape(self.proj_out(attended), (batch, height, width, channels)), (0, 3, 1, 2))
        return add(hidden, projected)


def _vae_checkpoint_bindings(owner: nn.Module, prefixes: dict[str, str], packed: int) -> dict[str, CheckpointBinding]:
    bindings: dict[str, CheckpointBinding] = {
        "bn_mean": CheckpointBinding("bn.running_mean", (TensorTransform("reshape", (1, packed, 1, 1)),)),
        "bn_var": CheckpointBinding("bn.running_var", (TensorTransform("reshape", (1, packed, 1, 1)),)),
    }
    for attr, prefix in prefixes.items():
        module = getattr(owner, attr)
        for param_name, binding in module.checkpoint_bindings(namespace="").items():
            source = binding.source
            assert isinstance(source, str)
            bindings[f"{attr}.{param_name}"] = CheckpointBinding(f"{prefix}.{source}", binding.transforms)
    return bindings


class Flux3VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, *, tile_size: tuple[int, int], bits: int) -> None:
        self.batch_norm_eps = config.batch_norm_eps
        self.depth_to_space = DepthToSpace(2, mode="CRD")
        packed = config.packed_latent_channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))

        self.bn_mean = nn.Parameter((1, packed, 1, 1))
        self.bn_var = nn.Parameter((1, packed, 1, 1))
        self.post_quant_conv = nn.Conv2d(config.latent_channels, config.latent_channels, 1, precision=precision)

        channels = config.block_out_channels[-1]
        self.conv_in = nn.Conv2d(config.latent_channels, channels, 3, padding=1, precision=precision)
        self.mid_block_1 = Flux3VAEResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attn_1 = Flux3VAEAttention(channels, config.norm_num_groups, bits)
        self.mid_block_2 = Flux3VAEResnet(channels, channels, config.norm_num_groups, bits)
        prefixes = {
            "post_quant_conv": "decoder.post_quant_conv",
            "conv_in": "decoder.conv_in",
            "mid_block_1": "decoder.mid.block_1",
            "mid_attn_1": "decoder.mid.attn_1",
            "mid_block_2": "decoder.mid.block_2",
        }
        cur_h = tile_size[0] // config.spatial_scale
        cur_w = tile_size[1] // config.spatial_scale
        self._up_stages: list[tuple[tuple[Flux3VAEResnet, ...], tuple[Resize2d, nn.Conv2d] | None]] = []
        for level in reversed(range(len(config.block_out_channels))):
            outputs = config.block_out_channels[level]
            blocks: list[Flux3VAEResnet] = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{level}_block_{layer}"
                block = Flux3VAEResnet(channels, outputs, config.norm_num_groups, bits)
                setattr(self, name, block)
                prefixes[name] = f"decoder.up.{level}.block.{layer}"
                blocks.append(block)
                channels = outputs
            upsample: tuple[Resize2d, nn.Conv2d] | None = None
            if level != 0:
                cur_h *= 2
                cur_w *= 2
                upsample_name = f"up_{level}_upsample"
                resize = Resize2d(size=(cur_h, cur_w), mode="nearest")
                conv = nn.Conv2d(channels, channels, 3, padding=1, precision=precision)
                setattr(self, upsample_name, conv)
                prefixes[upsample_name] = f"decoder.up.{level}.upsample.conv"
                upsample = (resize, conv)
            self._up_stages.append((tuple(blocks), upsample))
        self.norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        prefixes["norm_out"] = "decoder.norm_out"
        prefixes["conv_out"] = "decoder.conv_out"
        self._configure_bindings(prefixes, packed)

    def _configure_bindings(self, prefixes: dict[str, str], packed: int) -> None:
        self.set_checkpoint_bindings(_vae_checkpoint_bindings(self, prefixes, packed))

    def forward(self, latent_sample: Tensor) -> Tensor:
        std = sqrt(add(self.bn_var.value(), self.batch_norm_eps))
        latents = add(mul(latent_sample, std), self.bn_mean.value())
        latents = self.depth_to_space(latents)
        hidden = self.conv_in(self.post_quant_conv(latents))
        hidden = self.mid_block_2(self.mid_attn_1(self.mid_block_1(hidden)))
        for blocks, upsample in self._up_stages:
            for block in blocks:
                hidden = block(hidden)
            if upsample is not None:
                resize, conv = upsample
                hidden = conv(resize(hidden))
        return self.conv_out(silu(self.norm_out(hidden)))


class Flux3VAEEncoder(nn.Model):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        self.batch_norm_eps = config.batch_norm_eps
        self.latent_channels = config.latent_channels
        self.space_to_depth = SpaceToDepth(2, mode="CRD")
        packed = config.packed_latent_channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))

        self.bn_mean = nn.Parameter((1, packed, 1, 1))
        self.bn_var = nn.Parameter((1, packed, 1, 1))

        channels = config.block_out_channels[0]
        self.conv_in = nn.Conv2d(config.in_channels, channels, 3, padding=1, precision=precision)
        prefixes: dict[str, str] = {"conv_in": "encoder.conv_in"}
        self._down_stages: list[tuple[tuple[Flux3VAEResnet, ...], nn.Conv2d | None]] = []
        for level, outputs in enumerate(config.block_out_channels):
            blocks: list[Flux3VAEResnet] = []
            for layer in range(config.layers_per_block):
                name = f"down_{level}_block_{layer}"
                block = Flux3VAEResnet(channels, outputs, config.norm_num_groups, bits)
                setattr(self, name, block)
                prefixes[name] = f"encoder.down.{level}.block.{layer}"
                blocks.append(block)
                channels = outputs
            downsample: nn.Conv2d | None = None
            if level < len(config.block_out_channels) - 1:
                downsample_name = f"down_{level}_downsample"
                downsample = nn.Conv2d(channels, channels, 3, stride=2, padding=0, precision=precision)
                setattr(self, downsample_name, downsample)
                prefixes[downsample_name] = f"encoder.down.{level}.downsample.conv"
            self._down_stages.append((tuple(blocks), downsample))

        self.mid_block_1 = Flux3VAEResnet(channels, channels, config.norm_num_groups, bits)
        self.mid_attn_1 = Flux3VAEAttention(channels, config.norm_num_groups, bits)
        self.mid_block_2 = Flux3VAEResnet(channels, channels, config.norm_num_groups, bits)
        self.norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, 2 * config.latent_channels, 3, padding=1, precision=precision)
        self.quant_conv = nn.Conv2d(2 * config.latent_channels, 2 * config.latent_channels, 1, precision=precision)
        prefixes.update(
            {
                "mid_block_1": "encoder.mid.block_1",
                "mid_attn_1": "encoder.mid.attn_1",
                "mid_block_2": "encoder.mid.block_2",
                "norm_out": "encoder.norm_out",
                "conv_out": "encoder.conv_out",
                "quant_conv": "encoder.quant_conv",
            }
        )
        self._configure_bindings(prefixes, packed)

    def _configure_bindings(self, prefixes: dict[str, str], packed: int) -> None:
        self.set_checkpoint_bindings(_vae_checkpoint_bindings(self, prefixes, packed))

    def forward(self, image: Tensor) -> Tensor:
        hidden = self.conv_in(image)
        for blocks, downsample in self._down_stages:
            for block in blocks:
                hidden = block(hidden)
            if downsample is not None:
                hidden = downsample(pad(hidden, (0, 1, 0, 1)))
        hidden = self.mid_block_2(self.mid_attn_1(self.mid_block_1(hidden)))
        moments = self.quant_conv(self.conv_out(silu(self.norm_out(hidden))))
        mean = slice_tensor(moments, 1, 0, self.latent_channels)
        packed = self.space_to_depth(mean)
        inv_std = rsqrt(add(self.bn_var.value(), self.batch_norm_eps))
        return mul(sub(packed, self.bn_mean.value()), inv_std)


def compose_vae_decoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    latent_sample: tir.TensorHandle,
    tile_size: tuple[int, int],
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile VAE decoder stage."""
    decode = builder.stage(Flux3VAEDecoder(config, tile_size=tile_size, bits=bits))
    return graph.call(decode, latent_sample, outputs=1)


def compose_vae_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VAEConfig,
    *,
    image: tir.TensorHandle,
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the single-tile VAE encoder stage."""
    encode = builder.stage(Flux3VAEEncoder(config, bits))
    return graph.call(encode, image, outputs=1)
