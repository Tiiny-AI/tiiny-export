"""Native Craft PPLCNetV4 + SVTR + CTC text recognition model for PP-OCRv6."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import tiiny_ir as tir

from tiiny_craft import (
    AvgPool2d,
    CheckpointBinding,
    MaxPool2d,
    ProgramDefinition,
    Tensor,
    add,
    component,
    concat,
    define,
    gelu,
    hardsigmoid,
    hardswish,
    matmul,
    mul,
    nn,
    pad,
    program,
    reduce_mean,
    relu,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.registry import BindingRegistry


def _to_2tuple(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _apply_act(x: Tensor, name: str | None) -> Tensor:
    if name is None:
        return x
    if name == "relu":
        return relu(x)
    if name == "silu":
        return silu(x)
    if name == "gelu":
        return gelu(x, approximate=False)
    if name == "hardswish":
        return hardswish(x)
    if name == "hardsigmoid":
        return hardsigmoid(x)
    raise ValueError(f"unsupported PP-OCRv6 activation: {name!r}")


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None or in_features % 64 != 0 or out_features % 32 != 0:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class BlockSpec:
    kernel_size: int
    in_channels: int
    out_channels: int
    stride: tuple[int, int]
    use_se: bool


@dataclass(frozen=True)
class PPOCRv6BackboneConfig:
    stem_channels: tuple[int, int, int] = (3, 64, 128)
    stem_type: str = "large"
    stem_strides: tuple[int, ...] = (2, 1, 1, 2, 1)
    hidden_act: str = "relu"
    reduction: int = 4
    block_configs: tuple[tuple[BlockSpec, ...], ...] = ()

    @property
    def out_channels(self) -> int:
        return self.block_configs[-1][-1].out_channels

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PPOCRv6BackboneConfig:
        stages: list[tuple[BlockSpec, ...]] = []
        for stage in raw["block_configs"]:
            blocks = tuple(
                BlockSpec(
                    kernel_size=int(item[0]),
                    in_channels=int(item[1]),
                    out_channels=int(item[2]),
                    stride=_to_2tuple(item[3]),
                    use_se=bool(item[4]),
                )
                for item in stage
            )
            stages.append(blocks)
        return cls(
            stem_channels=tuple(int(v) for v in raw.get("stem_channels", (3, 64, 128))),  # type: ignore[arg-type]
            stem_type=str(raw.get("stem_type", "large")),
            stem_strides=tuple(int(v) for v in raw.get("stem_strides", (2, 1, 1, 2, 1))),
            hidden_act=str(raw.get("hidden_act", "relu")),
            reduction=int(raw.get("reduction", 4)),
            block_configs=tuple(stages),
        )


@dataclass(frozen=True)
class PPOCRv6RecConfig:
    backbone: PPOCRv6BackboneConfig
    hidden_size: int = 192
    num_attention_heads: int = 8
    qkv_bias: bool = True
    mlp_ratio: float = 4.0
    depth: int = 2
    head_out_channels: int = 18710
    hidden_act: str = "silu"
    layer_norm_eps: float = 1e-6
    conv_kernel_size: tuple[int, int] = (1, 7)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> PPOCRv6RecConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PPOCRv6RecConfig:
        return cls(
            backbone=PPOCRv6BackboneConfig.from_dict(raw["backbone_config"]),
            hidden_size=int(raw.get("hidden_size", 192)),
            num_attention_heads=int(raw.get("num_attention_heads", 8)),
            qkv_bias=bool(raw.get("qkv_bias", True)),
            mlp_ratio=float(raw.get("mlp_ratio", 4.0)),
            depth=int(raw.get("depth", 2)),
            head_out_channels=int(raw["head_out_channels"]),
            hidden_act=str(raw.get("hidden_act", "silu")),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-6)),
            conv_kernel_size=_to_2tuple(raw.get("conv_kernel_size", (1, 7))),
        )

    def feature_shape(self, height: int, width: int) -> tuple[int, int]:
        """Compute (feature_height, feature_width) right after backbone + AvgPool2d((3, 2))."""
        if self.backbone.stem_type == "large":
            h = (height + 2 * 1 - 3) // self.backbone.stem_strides[0] + 1
            w = (width + 2 * 1 - 3) // self.backbone.stem_strides[0] + 1
            h = (h + 2 * 1 - 3) // self.backbone.stem_strides[3] + 1
            w = (w + 2 * 1 - 3) // self.backbone.stem_strides[3] + 1
        else:
            h = (height + 2 * 1 - 3) // 2 + 1
            w = (width + 2 * 1 - 3) // 2 + 1
            h = (h + 2 * 1 - 3) // 2 + 1
            w = (w + 2 * 1 - 3) // 2 + 1
        for stage in self.backbone.block_configs:
            for block in stage:
                pad_hw = (block.kernel_size - 1) // 2
                sh, sw = block.stride
                h = (h + 2 * pad_hw - block.kernel_size) // sh + 1
                w = (w + 2 * pad_hw - block.kernel_size) // sw + 1
        if h % 3 != 0 or w % 2 != 0:
            raise ValueError(f"backbone output {(h, w)} is not divisible by AvgPool2d((3, 2)) for {(height, width)}")
        return h // 3, w // 2


class FusedConvBNAct(nn.Module):
    """Conv2d whose BatchNorm2d is folded offline into *.fused.{weight,bias}."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        *,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | None = None,
        groups: int = 1,
        activation: str | None = None,
        checkpoint_prefix: str,
    ) -> None:
        ks = _to_2tuple(kernel_size)
        pad_hw = ((ks[0] - 1) // 2, (ks[1] - 1) // 2) if padding is None else _to_2tuple(padding)
        self.activation = activation
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ks,
            stride=_to_2tuple(stride),
            padding=pad_hw,
            groups=groups,
            bias=True,
            precision=None,
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(f"{checkpoint_prefix}.fused.weight", absolute=True),
                "conv.bias": CheckpointBinding(f"{checkpoint_prefix}.fused.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        return _apply_act(self.conv(x), self.activation)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int, *, checkpoint_prefix: str) -> None:
        mid = channels // reduction
        self.conv0 = nn.Conv2d(channels, mid, kernel_size=1, bias=True, precision=None)
        self.conv2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True, precision=None)
        self.set_checkpoint_bindings(
            {
                "conv0.weight": CheckpointBinding(f"{checkpoint_prefix}.convolutions.0.weight", absolute=True),
                "conv0.bias": CheckpointBinding(f"{checkpoint_prefix}.convolutions.0.bias", absolute=True),
                "conv2.weight": CheckpointBinding(f"{checkpoint_prefix}.convolutions.2.weight", absolute=True),
                "conv2.bias": CheckpointBinding(f"{checkpoint_prefix}.convolutions.2.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        scale = reduce_mean(x, dim=(2, 3), keepdim=True)
        scale = hardsigmoid(self.conv2(relu(self.conv0(scale))))
        return mul(x, scale)


class PPLCNetV4LargeStem(nn.Model):
    def __init__(self, config: PPOCRv6BackboneConfig) -> None:
        c0, c1, c2 = config.stem_channels
        s0, s1, s2, s3, s4 = config.stem_strides
        prefix = "model.backbone.encoder.convolution"
        act = config.hidden_act
        self.stem1 = FusedConvBNAct(c0, c1, 3, stride=s0, activation=act, checkpoint_prefix=f"{prefix}.stem1")
        self.stem2a = FusedConvBNAct(
            c1, c1 // 2, 2, stride=s1, padding=0, activation=act, checkpoint_prefix=f"{prefix}.stem2a"
        )
        self.stem2b = FusedConvBNAct(
            c1 // 2, c1, 2, stride=s2, padding=0, activation=act, checkpoint_prefix=f"{prefix}.stem2b"
        )
        self.stem3 = FusedConvBNAct(c1 * 2, c1, 3, stride=s3, activation=act, checkpoint_prefix=f"{prefix}.stem3")
        self.stem4 = FusedConvBNAct(c1, c2, 1, stride=s4, activation=act, checkpoint_prefix=f"{prefix}.stem4")
        self.pool = MaxPool2d(kernel_size=2, stride=1, ceil_mode=True)

    @component(checkpoint="")
    def forward(self, pixel_values: Tensor) -> Tensor:
        embedding = self.stem1(pixel_values)
        embedding = pad(embedding, (0, 1, 0, 1))
        branch = self.stem2a(embedding)
        branch = pad(branch, (0, 1, 0, 1))
        branch = self.stem2b(branch)
        pooled = self.pool(embedding)
        merged = concat((pooled, branch), dim=1)
        return self.stem4(self.stem3(merged))


class PPLCNetV4SmallStem(nn.Model):
    def __init__(self, config: PPOCRv6BackboneConfig) -> None:
        c0, c1, c2 = config.stem_channels
        prefix = "model.backbone.encoder.convolution"
        self.conv1 = FusedConvBNAct(c0, c1, 3, stride=2, activation=None, checkpoint_prefix=f"{prefix}.conv1")
        self.conv2 = FusedConvBNAct(c1, c2, 3, stride=2, activation=None, checkpoint_prefix=f"{prefix}.conv2")

    @component(checkpoint="")
    def forward(self, pixel_values: Tensor) -> Tensor:
        return self.conv2(gelu(self.conv1(pixel_values), approximate=False))


class PPLCNetV4DepthwiseBlock(nn.Module):
    def __init__(self, spec: BlockSpec, *, reduction: int, checkpoint_prefix: str) -> None:
        self.has_residual = spec.in_channels == spec.out_channels and spec.stride == (1, 1)
        if self.has_residual:
            self.token_conv: nn.Module = nn.Conv2d(
                spec.in_channels,
                spec.out_channels,
                kernel_size=spec.kernel_size,
                stride=spec.stride,
                padding=spec.kernel_size // 2,
                groups=spec.in_channels,
                bias=True,
                precision=None,
            )
            self.set_checkpoint_bindings(
                {
                    "token_conv.weight": CheckpointBinding(f"{checkpoint_prefix}.token_conv.weight", absolute=True),
                    "token_conv.bias": CheckpointBinding(f"{checkpoint_prefix}.token_conv.bias", absolute=True),
                }
            )
        else:
            self.token_conv = FusedConvBNAct(
                spec.in_channels,
                spec.in_channels,
                spec.kernel_size,
                stride=spec.stride,
                padding=(spec.kernel_size - 1) // 2,
                groups=spec.in_channels,
                activation=None,
                checkpoint_prefix=f"{checkpoint_prefix}.token_conv",
            )
        self.se = (
            SqueezeExcitation(
                spec.in_channels, reduction, checkpoint_prefix=f"{checkpoint_prefix}.token_squeeze_excitation"
            )
            if spec.use_se
            else None
        )
        self.channel_conv1 = FusedConvBNAct(
            spec.in_channels,
            spec.in_channels * 2,
            1,
            activation=None,
            checkpoint_prefix=f"{checkpoint_prefix}.channel_conv1",
        )
        self.channel_conv2 = FusedConvBNAct(
            spec.in_channels * 2,
            spec.out_channels,
            1,
            activation=None,
            checkpoint_prefix=f"{checkpoint_prefix}.channel_conv2",
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.token_conv(x)
        if self.se is not None:
            x = self.se(x)
        residual = x
        x = self.channel_conv2(gelu(self.channel_conv1(x), approximate=False))
        if self.has_residual:
            x = add(residual, x)
        return x


class PPLCNetV4Stage(nn.Model):
    def __init__(self, specs: tuple[BlockSpec, ...], *, stage_idx: int, reduction: int) -> None:
        self.blocks = nn.ModuleList(
            tuple(
                PPLCNetV4DepthwiseBlock(
                    spec,
                    reduction=reduction,
                    checkpoint_prefix=f"model.backbone.encoder.blocks.{stage_idx}.blocks.{block_idx}",
                )
                for block_idx, spec in enumerate(specs)
            )
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class SVTRAttention(nn.Module):
    def __init__(
        self,
        config: PPOCRv6RecConfig,
        *,
        batch_size: int,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = _make_linear(self.embed_dim, 3 * self.embed_dim, bias=config.qkv_bias, bits=bits)
        self.projection = _make_linear(self.embed_dim, self.embed_dim, bias=True, bits=bits)

    def forward(self, x: Tensor) -> Tensor:
        b, s, h, d = self.batch_size, self.seq_len, self.num_heads, self.head_dim
        qkv = transpose(reshape(self.qkv(x), (b, s, 3, h, d)), (2, 0, 3, 1, 4))
        q = reshape(Slice(0, 0, 1)(qkv), (b, h, s, d))
        k = reshape(Slice(0, 1, 2)(qkv), (b, h, s, d))
        v = reshape(Slice(0, 2, 3)(qkv), (b, h, s, d))
        scores = matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)))
        weights = softmax(scores, dim=-1)
        out = reshape(transpose(matmul(weights, v), (0, 2, 1, 3)), (b, s, self.embed_dim))
        return self.projection(out)


class SVTRMLP(nn.Module):
    def __init__(self, config: PPOCRv6RecConfig, *, bits: Literal[4, 8] | None = None) -> None:
        hidden = int(config.hidden_size * config.mlp_ratio)
        self.act = config.hidden_act
        self.fc1 = _make_linear(config.hidden_size, hidden, bias=True, bits=bits)
        self.fc2 = _make_linear(hidden, config.hidden_size, bias=True, bits=bits)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(_apply_act(self.fc1(x), self.act))


class SVTRBlock(nn.Model):
    def __init__(
        self,
        config: PPOCRv6RecConfig,
        *,
        batch_size: int,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = SVTRAttention(config, batch_size=batch_size, seq_len=seq_len, bits=bits)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SVTRMLP(config, bits=bits)

    @component
    def forward(self, x: Tensor) -> Tensor:
        x = add(x, self.self_attn(self.layer_norm1(x)))
        return add(x, self.mlp(self.layer_norm2(x)))


class PPOCRv6NeckPre(nn.Model):
    def __init__(
        self,
        config: PPOCRv6RecConfig,
        *,
        batch_size: int,
        feat_height: int,
        feat_width: int,
    ) -> None:
        self.batch_size = batch_size
        self.channels = config.hidden_size
        self.seq_len = feat_height * feat_width
        in_ch = config.backbone.out_channels
        ks = config.conv_kernel_size
        self.avg_pool = AvgPool2d(kernel_size=(3, 2), stride=(3, 2))
        self.conv0 = FusedConvBNAct(
            in_ch,
            config.hidden_size,
            (1, 1),
            activation=config.hidden_act,
            checkpoint_prefix="head.encoder.conv_block.0",
        )
        self.conv1 = FusedConvBNAct(
            in_ch,
            config.hidden_size,
            (1, 1),
            activation=config.hidden_act,
            checkpoint_prefix="head.encoder.conv_block.1",
        )
        self.conv2 = FusedConvBNAct(
            config.hidden_size,
            config.hidden_size,
            ks,
            padding=(ks[0] // 2, ks[1] // 2),
            groups=config.hidden_size,
            activation=config.hidden_act,
            checkpoint_prefix="head.encoder.conv_block.2",
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pooled = self.avg_pool(x)
        residual = self.conv0(pooled)
        h = self.conv1(pooled)
        h = add(h, self.conv2(h))
        tokens = transpose(reshape(h, (self.batch_size, self.channels, self.seq_len)), (0, 2, 1))
        return tokens, residual


class PPOCRv6HeadPost(nn.Model):
    def __init__(
        self,
        config: PPOCRv6RecConfig,
        *,
        batch_size: int,
        feat_height: int,
        feat_width: int,
    ) -> None:
        self.batch_size = batch_size
        self.feat_height = feat_height
        self.feat_width = feat_width
        self.channels = config.hidden_size
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.head = nn.Linear(config.hidden_size, config.head_out_channels, bias=True, precision=None)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("head.encoder.norm.weight", absolute=True),
                "norm.bias": CheckpointBinding("head.encoder.norm.bias", absolute=True),
                "head.weight": CheckpointBinding("head.head.weight", absolute=True),
                "head.bias": CheckpointBinding("head.head.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, tokens: Tensor, residual: Tensor) -> Tensor:
        h = self.norm(tokens)
        h = transpose(reshape(h, (self.batch_size, self.feat_height, self.feat_width, self.channels)), (0, 3, 1, 2))
        h = add(h, residual)
        seq = transpose(reshape(h, (self.batch_size, self.channels, self.feat_width)), (0, 2, 1))
        return softmax(self.head(seq), dim=2)


class PPOCRv6RecModel(nn.Module):
    def __init__(
        self,
        config: PPOCRv6RecConfig,
        *,
        height: int = 48,
        width: int = 320,
        batch_size: int = 1,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        feat_h, feat_w = config.feature_shape(height, width)
        if feat_h != 1:
            raise ValueError(f"expected feature_height == 1 after AvgPool2d((3, 2)), got {feat_h}")
        self.stem: nn.Model = (
            PPLCNetV4LargeStem(config.backbone)
            if config.backbone.stem_type == "large"
            else PPLCNetV4SmallStem(config.backbone)
        )
        self.stages = nn.ModuleList(
            tuple(
                PPLCNetV4Stage(specs, stage_idx=idx, reduction=config.backbone.reduction)
                for idx, specs in enumerate(config.backbone.block_configs)
            )
        )
        self.neck_pre = PPOCRv6NeckPre(config, batch_size=batch_size, feat_height=feat_h, feat_width=feat_w)
        self.svtr_blocks = nn.ModuleList(
            (SVTRBlock(config, batch_size=batch_size, seq_len=feat_h * feat_w, bits=bits) for _ in range(config.depth)),
            checkpoint="head.encoder.svtr_block",
        )
        self.head_post = PPOCRv6HeadPost(config, batch_size=batch_size, feat_height=feat_h, feat_width=feat_w)

    @program
    def forward(self, pixel_values: Tensor) -> dict[str, Tensor]:
        x = self.stem(pixel_values)
        for stage in self.stages:
            x = stage(x)
        tokens, residual = self.neck_pre(x)
        for block in self.svtr_blocks:
            tokens = block(tokens)
        return {"probs": self.head_post(tokens, residual)}


@dataclass(frozen=True)
class PPOCRv6RecBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class PPOCRv6RecGraph:
    config: PPOCRv6RecConfig
    height: int = 48
    width: int = 320
    batch_size: int = 1
    bits: Literal[4, 8] | None = None

    @cached_property
    def model(self) -> PPOCRv6RecModel:
        return PPOCRv6RecModel(
            self.config,
            height=self.height,
            width=self.width,
            batch_size=self.batch_size,
            bits=self.bits,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        return define(
            self.model,
            tir.TensorSpec((self.batch_size, self.config.backbone.stem_channels[0], self.height, self.width)),
        )

    def build(self) -> PPOCRv6RecBuild:
        return PPOCRv6RecBuild(self.definition.program, self.definition.weight_registry)
