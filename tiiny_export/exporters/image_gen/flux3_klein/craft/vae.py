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
    Slice,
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
    softmax,
    sqrt,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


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
        key = mul(
            transpose(reshape(self.k(normalized), (batch, 1, height * width, channels)), (0, 1, 3, 2)),
            channels**-0.25,
        )
        value = reshape(self.v(normalized), (batch, 1, height * width, channels))
        probabilities = softmax(matmul(query, key, precision=HMFP(8, 8)), dim=-1)
        attended = reshape(matmul(probabilities, value, precision=HMFP(8, 8)), (batch, height * width, channels))
        projected = transpose(reshape(self.proj_out(attended), (batch, height, width, channels)), (0, 3, 1, 2))
        return add(hidden, projected)


class Flux3VAEDecoder(nn.Model):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        self.batch_norm_eps = config.batch_norm_eps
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
        self.up_names: list[tuple[tuple[str, ...], str | None]] = []
        for level in reversed(range(len(config.block_out_channels))):
            outputs = config.block_out_channels[level]
            names = []
            for layer in range(config.layers_per_block + 1):
                name = f"up_{level}_block_{layer}"
                setattr(self, name, Flux3VAEResnet(channels, outputs, config.norm_num_groups, bits))
                prefixes[name] = f"decoder.up.{level}.block.{layer}"
                names.append(name)
                channels = outputs
            upsample = None
            if level != 0:
                upsample = f"up_{level}_upsample"
                setattr(self, upsample, nn.Conv2d(channels, channels, 3, padding=1, precision=precision))
                prefixes[upsample] = f"decoder.up.{level}.upsample.conv"
            self.up_names.append((tuple(names), upsample))
        self.norm_out = nn.GroupNorm(config.norm_num_groups, channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, config.out_channels, 3, padding=1, precision=precision)
        prefixes["norm_out"] = "decoder.norm_out"
        prefixes["conv_out"] = "decoder.conv_out"

        bindings: dict[str, CheckpointBinding] = {
            "bn_mean": CheckpointBinding("bn.running_mean", (TensorTransform("reshape", (1, packed, 1, 1)),)),
            "bn_var": CheckpointBinding("bn.running_var", (TensorTransform("reshape", (1, packed, 1, 1)),)),
        }
        for name, prefix in prefixes.items():
            module = getattr(self, name)
            for parameter in module.named_parameters():
                if name == "mid_attn_1" and parameter.name in ("q.weight", "k.weight", "v.weight", "proj_out.weight"):
                    bindings[f"{name}.{parameter.name}"] = CheckpointBinding(
                        f"{prefix}.{parameter.name}",
                        (TensorTransform("reshape", (config.block_out_channels[-1], config.block_out_channels[-1])),),
                    )
                else:
                    bindings[f"{name}.{parameter.name}"] = CheckpointBinding(f"{prefix}.{parameter.name}")
        self.set_checkpoint_bindings(bindings)

    def forward(self, latent_sample: Tensor) -> Tensor:
        std = sqrt(add(self.bn_var.value(), self.batch_norm_eps))
        latents = add(mul(latent_sample, std), self.bn_mean.value())
        latents = DepthToSpace(2, mode="CRD")(latents)
        hidden = self.conv_in(self.post_quant_conv(latents))
        hidden = self.mid_block_2(self.mid_attn_1(self.mid_block_1(hidden)))
        for names, upsample in self.up_names:
            for name in names:
                hidden = getattr(self, name)(hidden)
            if upsample is not None:
                height, width = shape(hidden)[-2:]
                hidden = getattr(self, upsample)(Resize2d(size=(height * 2, width * 2), mode="nearest")(hidden))
        return self.conv_out(silu(self.norm_out(hidden)))


class Flux3VAEEncoder(nn.Model):
    def __init__(self, config: VAEConfig, bits: int) -> None:
        self.batch_norm_eps = config.batch_norm_eps
        self.latent_channels = config.latent_channels
        packed = config.packed_latent_channels
        precision = QuantizationPolicy(weights=WeightQuantization(bits=bits))

        self.bn_mean = nn.Parameter((1, packed, 1, 1))
        self.bn_var = nn.Parameter((1, packed, 1, 1))

        channels = config.block_out_channels[0]
        self.conv_in = nn.Conv2d(config.in_channels, channels, 3, padding=1, precision=precision)
        prefixes: dict[str, str] = {"conv_in": "encoder.conv_in"}
        self.down_names: list[tuple[tuple[str, ...], str | None]] = []
        for level, outputs in enumerate(config.block_out_channels):
            names = []
            for layer in range(config.layers_per_block):
                name = f"down_{level}_block_{layer}"
                setattr(self, name, Flux3VAEResnet(channels, outputs, config.norm_num_groups, bits))
                prefixes[name] = f"encoder.down.{level}.block.{layer}"
                names.append(name)
                channels = outputs
            downsample = None
            if level < len(config.block_out_channels) - 1:
                downsample = f"down_{level}_downsample"
                setattr(self, downsample, nn.Conv2d(channels, channels, 3, stride=2, padding=0, precision=precision))
                prefixes[downsample] = f"encoder.down.{level}.downsample.conv"
            self.down_names.append((tuple(names), downsample))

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

        bindings: dict[str, CheckpointBinding] = {
            "bn_mean": CheckpointBinding("bn.running_mean", (TensorTransform("reshape", (1, packed, 1, 1)),)),
            "bn_var": CheckpointBinding("bn.running_var", (TensorTransform("reshape", (1, packed, 1, 1)),)),
        }
        for name, prefix in prefixes.items():
            module = getattr(self, name)
            for parameter in module.named_parameters():
                if name == "mid_attn_1" and parameter.name in ("q.weight", "k.weight", "v.weight", "proj_out.weight"):
                    bindings[f"{name}.{parameter.name}"] = CheckpointBinding(
                        f"{prefix}.{parameter.name}",
                        (TensorTransform("reshape", (config.block_out_channels[-1], config.block_out_channels[-1])),),
                    )
                else:
                    bindings[f"{name}.{parameter.name}"] = CheckpointBinding(f"{prefix}.{parameter.name}")
        self.set_checkpoint_bindings(bindings)

    def forward(self, image: Tensor) -> Tensor:
        hidden = self.conv_in(image)
        for names, downsample in self.down_names:
            for name in names:
                hidden = getattr(self, name)(hidden)
            if downsample is not None:
                hidden = getattr(self, downsample)(pad(hidden, (0, 1, 0, 1)))
        hidden = self.mid_block_2(self.mid_attn_1(self.mid_block_1(hidden)))
        moments = self.quant_conv(self.conv_out(silu(self.norm_out(hidden))))
        mean = Slice(1, 0, self.latent_channels)(moments)
        packed = SpaceToDepth(2, mode="CRD")(mean)
        inv_std = rsqrt(add(self.bn_var.value(), self.batch_norm_eps))
        return mul(sub(packed, self.bn_mean.value()), inv_std)


def build_vae_decoder(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
    height, width = tile_size
    packed_scale = config.spatial_scale * 2
    if min(height, width) <= 0 or height % packed_scale or width % packed_scale:
        raise ValueError("FLUX 3 VAE tile dimensions must be positive multiples of 16")
    builder = GraphBuilder(bits)
    decode = builder.stage(Flux3VAEDecoder(config, bits))
    latent = tir.TensorSpec((1, config.packed_latent_channels, height // packed_scale, width // packed_scale))
    graph = tir.GraphBuilder({"latent_sample": latent})
    (lat,) = graph.inputs
    program = graph.build({"sample": graph.call(decode, lat, outputs=1)})
    return builder.finish(
        f"vae_decoder_{width}x{height}",
        "vae_decoder",
        program,
        {"latent_sample": latent},
        {"sample": tir.TensorSpec((1, config.out_channels, height, width))},
    )


def build_vae_encoder(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
    height, width = tile_size
    packed_scale = config.spatial_scale * 2
    if min(height, width) <= 0 or height % packed_scale or width % packed_scale:
        raise ValueError("FLUX 3 VAE tile dimensions must be positive multiples of 16")
    builder = GraphBuilder(bits)
    encode = builder.stage(Flux3VAEEncoder(config, bits))
    image = tir.TensorSpec((1, config.in_channels, height, width))
    graph = tir.GraphBuilder({"image": image})
    (img,) = graph.inputs
    program = graph.build({"latent_sample": graph.call(encode, img, outputs=1)})
    return builder.finish(
        f"vae_encoder_{width}x{height}",
        "vae_encoder",
        program,
        {"image": image},
        {
            "latent_sample": tir.TensorSpec(
                (1, config.packed_latent_channels, height // packed_scale, width // packed_scale)
            )
        },
    )
