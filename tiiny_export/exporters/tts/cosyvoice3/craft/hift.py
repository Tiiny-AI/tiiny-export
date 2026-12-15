"""Native Craft graph builder for CosyVoice3 causal HiFT convolutional core."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Slice,
    SnakeBeta,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    leaky_relu,
    maximum,
    mul,
    nn,
    pad,
    reshape,
    transpose,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft import (
    ComponentGraph,
    CraftGraphSpec,
    GraphBuilder,
    default_cpp_v2_build_options,
)

from .config import CosyVoice3HiFTCraftConfig


# Keep the waveform path and the first source injection at A16 for BF16 agreement.
_HIFT_INT8 = QuantizationPolicy(weights=WeightQuantization(bits=8), activations=ActivationQuantization(bits=16))


def _activate(x: Tensor, slope: float, *, int8: bool) -> Tensor:
    # XH2's LeakyReLU rounds small negative values too coarsely for the source spectrum.
    if int8 and 0.0 <= slope <= 1.0:
        return maximum(x, mul(x, slope))
    return leaky_relu(x, negative_slope=slope)


def _causal_padding(kernel_size: int, dilation: int) -> int:
    return ((kernel_size * dilation - dilation) // 2) * 2 + (kernel_size + 1) % 2


class _HiFTCausalConv1d(nn.Module):
    """Causal convolution on frame-major features, with separate columns for dilation phases."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        *,
        dilation: int = 1,
        causal_type: str = "left",
        frames: int,
        weight_prefix: str,
        precision: QuantizationPolicy | None,
    ) -> None:
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.frames = int(frames)
        self.pad_amount = _causal_padding(kernel_size, dilation)
        self.pad_pair = (self.pad_amount, 0) if causal_type == "left" else (0, self.pad_amount)
        self.phases = dilation if precision is not None else 1
        self.tail = -self.frames % self.phases
        transforms = ()
        if self.phases > 1:
            # Split the time axis into dilation phases, completing the final row in the causal halo.
            if self.pad_pair != ((kernel_size - 1) * dilation, 0):
                raise ValueError("HiFT dilated convolutions need left causal padding")
            self.pad_pair = (self.pad_amount, self.tail)
            kernel = (kernel_size, 1)
            transforms = (TensorTransform("reshape", (out_c, in_c, *kernel)),)
        else:
            kernel = (1, kernel_size)
        self.conv = nn.Conv2d(
            in_c, out_c, kernel, dilation=(1, dilation // self.phases), layout="NHWC", bias=True, precision=precision
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(
                    f"craft.cosyvoice3.hift_wn.{weight_prefix}|weight", transforms, absolute=True
                ),
                "conv.bias": CheckpointBinding(f"{weight_prefix}.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        padded = pad(x, (0, 0, *self.pad_pair)) if self.pad_amount else x
        length = self.frames + self.tail
        if self.phases == 1:
            window = reshape(padded, (1, 1, length + self.pad_amount, self.in_c))
        else:
            rows = (length + self.pad_amount) // self.phases
            window = reshape(padded, (1, rows, self.phases, self.in_c))
        out = reshape(self.conv(window), (1, length, self.out_c))
        return Slice(1, 0, self.frames)(out) if self.tail else out


class _HiFTDownsampleConv1d(nn.Module):
    """Causal strided Conv1d downsample matching ``CausalConv1dDownSample``."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        stride: int,
        *,
        in_frames: int,
        out_frames: int,
        weight_prefix: str,
        precision: QuantizationPolicy | None,
    ) -> None:
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.in_frames = int(in_frames)
        self.out_frames = int(out_frames)
        self.pad_amount = int(stride) - 1
        self.packed_stride = stride if precision is not None else 1
        if self.packed_stride > 1:
            if kernel_size != 2 * stride or in_frames + self.pad_amount != (out_frames + 1) * stride:
                raise ValueError("HiFT source strides require two full kernel phases")
            transforms = (
                TensorTransform("reshape", (out_c, in_c, 2, stride)),
                TensorTransform.transpose(0, 1, 3, 2),
                TensorTransform("reshape", (out_c, in_c * stride, 1, 2)),
            )
            self.conv = nn.Conv2d(in_c * stride, out_c, (1, 2), layout="NHWC", bias=True, precision=precision)
        else:
            transforms = ()
            self.conv = nn.Conv2d(
                in_c, out_c, (1, kernel_size), stride=(1, stride), layout="NHWC", bias=True, precision=precision
            )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(
                    f"craft.cosyvoice3.hift_wn.{weight_prefix}|weight", transforms, absolute=True
                ),
                "conv.bias": CheckpointBinding(f"{weight_prefix}.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        padded = pad(x, (0, 0, self.pad_amount, 0)) if self.pad_amount else x
        if self.packed_stride > 1:
            blocks = reshape(padded, (1, self.out_frames + 1, self.packed_stride, self.in_c))
            packed = transpose(blocks, (0, 1, 3, 2))
            window = reshape(packed, (1, 1, self.out_frames + 1, self.in_c * self.packed_stride))
        else:
            window = reshape(padded, (1, 1, self.in_frames + self.pad_amount, self.in_c))
        return reshape(self.conv(window), (1, self.out_frames, self.out_c))


class _HiFTUpsampleConv1d(nn.Module):
    """Nearest upsample + causal left-padded Conv1d matching ``CausalConv1dUpsample``."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        rate: int,
        *,
        in_frames: int,
        weight_prefix: str,
        precision: QuantizationPolicy | None,
    ) -> None:
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.in_frames = int(in_frames)
        self.rate = int(rate)
        self.up_frames = self.in_frames * self.rate
        self.fold = precision is not None
        if self.fold:
            self.pad_amount = (kernel_size - 1 + rate - 1) // rate
            self.conv = nn.Conv2d(
                in_c, out_c * rate, (1, self.pad_amount + 1), layout="NHWC", bias=True, precision=precision
            )
            # The resolver emits all output channels of a phase together.
            indices = tuple(range(out_c)) * rate
            self.set_checkpoint_bindings(
                {
                    "conv.weight": CheckpointBinding(
                        f"craft.cosyvoice3.hift_upsample.{rate}|{weight_prefix}", absolute=True
                    ),
                    "conv.bias": CheckpointBinding(
                        f"{weight_prefix}.bias", (TensorTransform.take(axis=0, indices=indices),), absolute=True
                    ),
                }
            )
            return
        self.pad_amount = int(kernel_size) - 1
        self.conv = nn.Conv2d(in_c, out_c, (1, kernel_size), layout="NHWC", bias=True, precision=None)
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(f"craft.cosyvoice3.hift_wn.{weight_prefix}|weight", absolute=True),
                "conv.bias": CheckpointBinding(f"{weight_prefix}.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        if self.fold:
            padded = pad(x, (0, 0, self.pad_amount, 0))
            window = reshape(padded, (1, 1, self.in_frames + self.pad_amount, self.in_c))
            return reshape(self.conv(window), (1, self.up_frames, self.out_c))
        base = reshape(x, (1, self.in_frames, 1, self.in_c))
        up = reshape(concat((base,) * self.rate, dim=2), (1, self.up_frames, self.in_c))
        padded = pad(up, (0, 0, self.pad_amount, 0))
        out = self.conv(reshape(padded, (1, 1, self.up_frames + self.pad_amount, self.in_c)))
        return reshape(out, (1, self.up_frames, self.out_c))


class _HiFTSnake(nn.Module):
    """FP16-safe Snake activation backed by native ``tiiny_craft.SnakeBeta``."""

    def __init__(self, channels: int, *, weight_prefix: str) -> None:
        shape = (1, 1, channels)
        transform = (TensorTransform("reshape", shape),)
        self.alpha_scale = nn.Parameter(shape)
        self.beta_safe = nn.Parameter(shape)
        self.op = SnakeBeta(eps=0.0)
        self.set_checkpoint_bindings(
            {
                "alpha_scale": CheckpointBinding(
                    f"craft.cosyvoice3.hift_snake.{weight_prefix}|alpha_scale", transform, absolute=True
                ),
                "beta_safe": CheckpointBinding(
                    f"craft.cosyvoice3.hift_snake.{weight_prefix}|beta_safe", transform, absolute=True
                ),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x, self.alpha_scale.value(), self.beta_safe.value())


class _HiFTResBlock(nn.Module):
    """Three-dilation Snake + CausalConv1d residual block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        *,
        frames: int,
        weight_prefix: str,
        precision: QuantizationPolicy | None,
    ) -> None:
        self.convs1 = nn.ModuleList(
            [
                _HiFTCausalConv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=d,
                    frames=frames,
                    weight_prefix=f"{weight_prefix}.convs1.{idx}",
                    precision=precision,
                )
                for idx, d in enumerate(dilations)
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                _HiFTCausalConv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=1,
                    frames=frames,
                    weight_prefix=f"{weight_prefix}.convs2.{idx}",
                    precision=precision,
                )
                for idx in range(len(dilations))
            ]
        )
        self.acts1 = nn.ModuleList(
            [_HiFTSnake(channels, weight_prefix=f"{weight_prefix}.activations1.{idx}") for idx in range(len(dilations))]
        )
        self.acts2 = nn.ModuleList(
            [_HiFTSnake(channels, weight_prefix=f"{weight_prefix}.activations2.{idx}") for idx in range(len(dilations))]
        )

    def forward(self, x: Tensor) -> Tensor:
        h = x
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True):
            xt = c2(a2(c1(a1(h))))
            h = add(h, xt)
        return h


class HiFTPre(nn.Model):
    def __init__(
        self, cfg: CosyVoice3HiFTCraftConfig, *, frames: int, precision: QuantizationPolicy | None = None
    ) -> None:
        self.conv = _HiFTCausalConv1d(
            cfg.in_channels,
            cfg.base_channels,
            cfg.conv_pre_look_right + 1,
            causal_type="right",
            frames=frames,
            weight_prefix="conv_pre",
            precision=precision,
        )

    @component(checkpoint="")
    def forward(self, mel: Tensor) -> Tensor:
        return self.conv(transpose(mel, (0, 2, 1)))


class HiFTStage(nn.Model):
    """One HiFT upsample + source fusion + averaged Multi-Receptive-Field residual blocks."""

    def __init__(
        self,
        cfg: CosyVoice3HiFTCraftConfig,
        *,
        stage_idx: int,
        in_frames: int,
        source_frames: int,
        in_c: int,
        out_c: int,
        downsample_rate: int,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.int8 = precision is not None
        self.stage_idx = int(stage_idx)
        self.lrelu_slope = float(cfg.lrelu_slope)
        rate = cfg.upsample_rates[stage_idx]
        up_k = cfg.upsample_kernel_sizes[stage_idx]
        self.up = _HiFTUpsampleConv1d(
            in_c,
            out_c,
            up_k,
            rate,
            in_frames=in_frames,
            weight_prefix=f"ups.{stage_idx}",
            precision=precision,
        )
        out_frames = in_frames * rate
        if stage_idx == len(cfg.upsample_rates) - 1:
            out_frames += 1

        source_precision = precision
        if self.int8 and stage_idx > 0:
            source_precision = QuantizationPolicy(weights=WeightQuantization(bits=8))
        if downsample_rate == 1:
            self.source_down = _HiFTCausalConv1d(
                cfg.source_channels,
                out_c,
                1,
                frames=out_frames,
                weight_prefix=f"source_downs.{stage_idx}",
                precision=source_precision,
            )
        else:
            self.source_down = _HiFTDownsampleConv1d(
                cfg.source_channels,
                out_c,
                downsample_rate * 2,
                downsample_rate,
                in_frames=source_frames,
                out_frames=out_frames,
                weight_prefix=f"source_downs.{stage_idx}",
                precision=source_precision,
            )
        self.source_res = _HiFTResBlock(
            out_c,
            cfg.source_resblock_kernel_sizes[stage_idx],
            cfg.source_resblock_dilation_sizes[stage_idx],
            frames=out_frames,
            weight_prefix=f"source_resblocks.{stage_idx}",
            precision=source_precision,
        )
        num_kernels = len(cfg.resblock_kernel_sizes)
        self.inv_kernels = 1.0 / float(num_kernels)
        self.resblocks = nn.ModuleList(
            [
                _HiFTResBlock(
                    out_c,
                    cfg.resblock_kernel_sizes[j],
                    cfg.resblock_dilation_sizes[j],
                    frames=out_frames,
                    weight_prefix=f"resblocks.{stage_idx * num_kernels + j}",
                    precision=precision,
                )
                for j in range(num_kernels)
            ]
        )

    @component(checkpoint="")
    def forward(self, x: Tensor, source_spectrum: Tensor) -> Tensor:
        h = self.up(_activate(x, self.lrelu_slope, int8=self.int8))
        if self.stage_idx == 2:
            h = concat((Slice(1, 1, 2)(h), h), dim=1)
        si = self.source_res(self.source_down(transpose(source_spectrum, (0, 2, 1))))
        h = add(h, si)
        acc = self.resblocks[0](h)
        for rb in self.resblocks[1:]:
            acc = add(acc, rb(h))
        return mul(acc, self.inv_kernels)


class HiFTPost(nn.Model):
    def __init__(
        self, cfg: CosyVoice3HiFTCraftConfig, *, in_c: int, out_frames: int, precision: QuantizationPolicy | None = None
    ) -> None:
        self.int8 = precision is not None
        self.conv = _HiFTCausalConv1d(
            in_c,
            cfg.source_channels,
            7,
            causal_type="left",
            frames=out_frames,
            weight_prefix="conv_post",
            precision=precision,
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        return transpose(self.conv(_activate(x, 0.01, int8=self.int8)), (0, 2, 1))


def build_cosyvoice3_hift(
    cfg: CosyVoice3HiFTCraftConfig,
    *,
    frames: int,
    graph_name: str = "cosyvoice3_hift",
    head_bits: int = 8,
    act_bits: int = 16,
) -> ComponentGraph:
    """Build stateless causal HiFT core Craft graph matching ``HiFTCore``."""
    out_frames = frames * cfg.upsample_factor + 1
    inputs = {
        "mel": tir.TensorSpec((1, cfg.in_channels, frames)),
        "source_spectrum": tir.TensorSpec((1, cfg.source_channels, out_frames)),
    }
    outputs = {"spectrum": tir.TensorSpec((1, cfg.source_channels, out_frames))}

    # Match CausalHiFTGenerator downsample cumulative rates per stage.
    rev_rates = [1, *cfg.upsample_rates[::-1][:-1]]
    cum_rates: list[int] = []
    acc = 1
    for r in rev_rates:
        acc *= r
        cum_rates.append(acc)
    downsample_rates = tuple(cum_rates[::-1])

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    mel, source_spectrum = graph.inputs

    precision = QuantizationPolicy(
        weights=WeightQuantization(bits=head_bits),
        activations=ActivationQuantization(bits=act_bits),
    )
    h = graph.call(builder.stage(HiFTPre(cfg, frames=frames, precision=precision), prefix="pre"), mel)
    cur_frames = frames
    out_c = cfg.base_channels
    for idx, rate in enumerate(cfg.upsample_rates):
        in_c = cfg.base_channels // (2**idx)
        out_c = cfg.base_channels // (2 ** (idx + 1))
        h = graph.call(
            builder.stage(
                HiFTStage(
                    cfg,
                    stage_idx=idx,
                    in_frames=cur_frames,
                    source_frames=out_frames,
                    in_c=in_c,
                    out_c=out_c,
                    downsample_rate=downsample_rates[idx],
                    precision=precision,
                ),
                prefix=f"stage.{idx}",
            ),
            h,
            source_spectrum,
        )
        cur_frames *= rate
    assert cur_frames + 1 == out_frames
    spectrum = graph.call(
        builder.stage(HiFTPost(cfg, in_c=out_c, out_frames=out_frames, precision=precision), prefix="post"), h
    )
    return builder.finish(
        graph_name,
        "hift",
        graph.build({"spectrum": spectrum}),
        inputs,
        outputs,
    )


def build_cosyvoice3_hift_spec(
    cfg: CosyVoice3HiFTCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    frames: int,
    head_bits: int = 8,
    act_bits: int = 16,
) -> CraftGraphSpec:
    built = build_cosyvoice3_hift(cfg, frames=frames, graph_name=graph_name, head_bits=head_bits, act_bits=act_bits)
    return CraftGraphSpec(
        component="hift",
        bucket=bucket,
        name=built.name,
        weight_group="hift",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )


__all__ = [
    "CosyVoice3HiFTCraftConfig",
    "HiFTPost",
    "HiFTPre",
    "HiFTStage",
    "build_cosyvoice3_hift",
    "build_cosyvoice3_hift_spec",
]
