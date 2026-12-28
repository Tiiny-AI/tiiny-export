"""Craft streaming CausalEncoder and CausalDecoder graphs for VoxCPM2 AudioVAE."""

from __future__ import annotations

import math

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Slice,
    SnakeBeta,
    Tensor,
    TensorTransform,
    add,
    concat,
    constant,
    expand,
    full,
    mul,
    nn,
    pad,
    reshape,
    tanh,
    transpose,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    polyphase_bias_transforms,
    polyphase_conv_transpose1d_transforms,
    unpack_polyphase_conv1d,
)

from .config import (
    VoxCPM2AudioVAEConfig,
    VoxCPM2VAEStateSlice,
    compute_vae_decoder_state_specs,
    compute_vae_encoder_state_specs,
)


# W8A16 reduces waveform and feature drift over consecutive AudioVAE chunks.
_AUDIO_W8A16 = QuantizationPolicy(weights=WeightQuantization(bits=8), activations=ActivationQuantization(bits=16))


def _causal_filter(
    in_channels: int,
    out_channels: int,
    kernel: tuple[int, int],
    *,
    stride: int,
    dilation: tuple[int, int],
    groups: int,
    precision: QuantizationPolicy | None,
) -> tuple[nn.Conv2d, tuple[TensorTransform, ...]]:
    if dilation != (1, 1):
        precision = None
    if (
        precision == _AUDIO_W8A16
        and in_channels == out_channels == groups
        and groups in (32, 64)
        and math.prod(kernel) == 7
    ):
        # The two narrow widths run faster as one W8A16 group. Each filter starts C+1
        # positions after the previous one, placing its seven taps on the diagonal.
        channels = in_channels
        transforms = (
            TensorTransform.pad(axis=1, after=channels),
            TensorTransform("reshape", (channels * (channels + 1), 7)),
            TensorTransform.narrow(axis=0, start=0, length=channels * channels),
            TensorTransform("reshape", (channels, channels, *kernel)),
        )
        groups = 1
    else:
        transforms = (TensorTransform("reshape", (out_channels, in_channels // groups, *kernel)),)
    conv = nn.Conv2d(
        in_channels,
        out_channels,
        kernel,
        stride=(1, stride),
        dilation=dilation,
        groups=groups,
        bias=True,
        precision=precision if groups == 1 else None,
    )
    return conv, transforms


def _zero_interleave_1d(x: Tensor, *, batch: int, channels: int, length: int, stride: int) -> Tensor:
    """Return NCHW tensor [B, C, 1, (L - 1) * stride + 1] with zeros inserted between samples."""
    if stride == 1:
        return reshape(x, (batch, channels, 1, length))
    x5 = reshape(x, (batch, channels, 1, length, 1))
    zeros = mul(x5, 0.0)
    interleaved = reshape(
        concat((x5, *(zeros for _ in range(stride - 1))), dim=4),
        (batch, channels, 1, length * stride),
    )
    return Slice(3, 0, (length - 1) * stride + 1)(interleaved)


class _Snake1d(nn.Module):
    """CausalDecoder/Encoder Snake1d activation via finite safe denominator."""

    def __init__(self, channels: int) -> None:
        self.alpha = nn.Parameter((1, channels, 1), binding=CheckpointBinding("alpha"))
        self.beta = nn.Parameter((1, channels, 1), binding=CheckpointBinding("snake_beta_safe"))
        self.op = SnakeBeta(eps=0.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x, self.alpha.value(), self.beta.value())


class VoxCPM2CausalConv1dStage(nn.Model):
    """CausalConv1d lowered to valid 2D conv with optional flat state slicing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        pad_len: int = 0,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice | None = None,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_frames = in_frames
        self.pad_len = pad_len
        self.state_slice = state_slice
        self.total_len = in_frames + pad_len
        self.out_len = (self.total_len - dilation * (kernel_size - 1) - 1) // stride + 1
        if self.out_len <= 0:
            raise ValueError("CausalConv1d produces empty output")

        self.conv, transforms = _causal_filter(
            in_channels,
            out_channels,
            (1, kernel_size),
            stride=stride,
            dilation=(1, dilation),
            groups=groups,
            precision=precision,
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding("weight_norm_fused", transforms),
                "conv.bias": CheckpointBinding("bias"),
            }
        )

    def _run_conv(self, x: Tensor, flat_state: Tensor | None) -> tuple[Tensor, Tensor | None]:
        if self.state_slice is None:
            out = reshape(
                self.conv(reshape(x, (1, self.in_channels, 1, self.in_frames))),
                (1, self.out_channels, self.out_len),
            )
            return out, None
        assert flat_state is not None
        s = self.state_slice
        prev = reshape(Slice(1, s.offset, s.offset + s.numel)(flat_state), s.shape)
        joined = concat((prev, x), dim=2)
        new_hist = Slice(2, self.in_frames, self.total_len)(joined)
        out = reshape(
            self.conv(reshape(joined, (1, self.in_channels, 1, self.total_len))),
            (1, self.out_channels, self.out_len),
        )
        return out, reshape(new_hist, (1, s.numel))

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        out, flat_new = self._run_conv(x, flat_state)
        assert flat_new is not None
        return out, flat_new


class VoxCPM2StatelessPointwiseStage(nn.Model):
    """Pointwise k=1 CausalConv1d (pad=0) with no streaming state."""

    def __init__(
        self, in_channels: int, out_channels: int, *, in_frames: int, precision: QuantizationPolicy | None = None
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_frames = in_frames
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
            precision=precision,
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(
                    "weight_norm_fused",
                    (TensorTransform("reshape", (out_channels, in_channels, 1, 1)),),
                ),
                "conv.bias": CheckpointBinding("bias"),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(reshape(x, (1, self.in_channels, 1, self.in_frames)))
        return reshape(out, (1, self.out_channels, self.in_frames))


class VoxCPM2CausalTransposeConv1dStage(nn.Model):
    """Streaming CausalTransposeConv1d lowered via valid polyphase Conv2d (or fallback)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int,
        trim_right: int,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice,
        use_polyphase: bool = True,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.in_frames = in_frames
        self.state_slice = state_slice
        ctx = (kernel_size - 1) // stride
        self.ctx = ctx
        self.total_len = ctx + in_frames
        left = ctx * stride
        raw_len = (self.total_len - 1) * stride + kernel_size
        end = raw_len - trim_right
        self.out_len = end - left
        sub_kernel = kernel_size // stride
        self.use_polyphase = bool(
            use_polyphase
            and kernel_size % stride == 0
            and left == (sub_kernel - 1) * stride
            and trim_right == kernel_size - stride
        )

        if self.use_polyphase:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels * stride,
                (1, sub_kernel),
                stride=(1, 1),
                padding=(0, 0),
                bias=True,
                precision=precision,
            )
            self.set_checkpoint_bindings(
                {
                    "conv.weight": CheckpointBinding(
                        "weight_norm_fused",
                        polyphase_conv_transpose1d_transforms(in_channels, out_channels, kernel_size, stride),
                    ),
                    "conv.bias": CheckpointBinding("bias", polyphase_bias_transforms(out_channels, stride)),
                }
            )
            return

        self.pad_left = (kernel_size - 1) - left
        self.pad_right = (kernel_size - 1) - (raw_len - end)
        self.need_post_slice = self.pad_left < 0 or self.pad_right < 0
        if self.need_post_slice:
            self.pad_left = kernel_size - 1
            self.pad_right = kernel_size - 1
            self.conv_out_len = raw_len
        else:
            self.conv_out_len = self.out_len
        self.slice_start = left
        self.slice_end = end

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, kernel_size),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
            precision=precision,
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(
                    "weight_norm_fused",
                    (
                        TensorTransform.transpose(1, 0, 2),
                        TensorTransform.take(axis=2, indices=tuple(range(kernel_size - 1, -1, -1))),
                        TensorTransform("reshape", (out_channels, in_channels, 1, kernel_size)),
                    ),
                ),
                "conv.bias": CheckpointBinding("bias"),
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        s = self.state_slice
        prev = reshape(Slice(1, s.offset, s.offset + s.numel)(flat_state), s.shape)
        joined = concat((prev, x), dim=2)
        new_hist = Slice(2, self.in_frames, self.total_len)(joined)
        if self.use_polyphase:
            packed = self.conv(reshape(joined, (1, self.in_channels, 1, self.total_len)))
            out = unpack_polyphase_conv1d(
                packed,
                batch=1,
                out_channels=self.out_channels,
                conv_len=self.in_frames,
                stride=self.stride,
            )
            return out, reshape(new_hist, (1, s.numel))

        spaced = _zero_interleave_1d(
            joined, batch=1, channels=self.in_channels, length=self.total_len, stride=self.stride
        )
        if self.pad_left > 0 or self.pad_right > 0:
            spaced = pad(spaced, (self.pad_left, self.pad_right))
        out = reshape(self.conv(spaced), (1, self.out_channels, self.conv_out_len))
        if self.need_post_slice:
            out = Slice(2, self.slice_start, self.slice_end)(out)
        return out, reshape(new_hist, (1, s.numel))


class VoxCPM2ResidualUnitStage(nn.Model):
    """CausalResidualUnit: Snake1d -> dilated CausalConv1d(k=7) -> Snake1d -> CausalConv1d(k=1) + skip."""

    def __init__(
        self,
        channels: int,
        *,
        dilation: int,
        groups: int,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = channels
        self.in_frames = in_frames
        self.pad_len = 6 * dilation
        self.total_len = self.pad_len + in_frames
        self.state_slice = state_slice

        # Each column holds one dilation phase, so all seven taps become contiguous rows.
        phases = dilation if precision is not None else 1
        self.tail = -in_frames % phases
        kernel = (7, 1) if phases > 1 else (1, 7)
        spacing = (1, dilation // phases)
        self.conv_shape = (
            (1, channels, (self.total_len + self.tail) // phases, phases)
            if phases > 1
            else (1, channels, 1, self.total_len)
        )
        self.snake1 = _Snake1d(channels)
        self.conv1, transforms = _causal_filter(
            channels,
            channels,
            kernel,
            stride=1,
            dilation=spacing,
            groups=groups,
            precision=precision,
        )
        self.snake2 = _Snake1d(channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            (1, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
            precision=precision,
        )
        self.set_checkpoint_bindings(
            {
                "snake1.alpha": CheckpointBinding("block.0.alpha"),
                "snake1.beta": CheckpointBinding("block.0.snake_beta_safe"),
                "conv1.weight": CheckpointBinding("block.1.weight_norm_fused", transforms),
                "conv1.bias": CheckpointBinding("block.1.bias"),
                "snake2.alpha": CheckpointBinding("block.2.alpha"),
                "snake2.beta": CheckpointBinding("block.2.snake_beta_safe"),
                "conv2.weight": CheckpointBinding(
                    "block.3.weight_norm_fused",
                    (TensorTransform("reshape", (channels, channels, 1, 1)),),
                ),
                "conv2.bias": CheckpointBinding("block.3.bias"),
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        h = self.snake1(x)
        s = self.state_slice
        prev = reshape(Slice(1, s.offset, s.offset + s.numel)(flat_state), s.shape)
        # Complete the final row when joining history. Keep the extra samples out of both outputs.
        if self.tail:
            zeros = full((1, self.in_channels, self.tail), 0.0, dtype="float16")
            joined = concat((prev, h, zeros), dim=2)
        else:
            joined = concat((prev, h), dim=2)
        new_hist = Slice(2, self.in_frames, self.total_len)(joined)
        h = reshape(
            self.conv1(reshape(joined, self.conv_shape)),
            (1, self.in_channels, self.in_frames + self.tail),
        )
        if self.tail:
            h = Slice(2, 0, self.in_frames)(h)
        h = self.snake2(h)
        h = reshape(
            self.conv2(reshape(h, (1, self.in_channels, 1, self.in_frames))),
            (1, self.in_channels, self.in_frames),
        )
        return add(x, h), reshape(new_hist, (1, s.numel))


class VoxCPM2EncoderDownsampleStage(nn.Model):
    """Snake1d -> strided CausalConv1d matching tail of CausalEncoderBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_frames = in_frames
        self.state_slice = state_slice
        pad_len = 2 * math.ceil(stride / 2) - (stride % 2)
        self.total_len = pad_len + in_frames
        self.out_len = (self.total_len - 2 * stride) // stride + 1
        self.snake = _Snake1d(in_channels)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, 2 * stride),
            stride=(1, stride),
            padding=(0, 0),
            bias=True,
            precision=precision,
        )
        self.set_checkpoint_bindings(
            {
                "snake.alpha": CheckpointBinding("block.3.alpha"),
                "snake.beta": CheckpointBinding("block.3.snake_beta_safe"),
                "conv.weight": CheckpointBinding(
                    "block.4.weight_norm_fused",
                    (TensorTransform("reshape", (out_channels, in_channels, 1, 2 * stride)),),
                ),
                "conv.bias": CheckpointBinding("block.4.bias"),
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        h = self.snake(x)
        s = self.state_slice
        prev = reshape(Slice(1, s.offset, s.offset + s.numel)(flat_state), s.shape)
        joined = concat((prev, h), dim=2)
        new_hist = Slice(2, self.in_frames, self.total_len)(joined)
        out = reshape(
            self.conv(reshape(joined, (1, self.in_channels, 1, self.total_len))),
            (1, self.out_channels, self.out_len),
        )
        return out, reshape(new_hist, (1, s.numel))


class VoxCPM2DecoderUpsampleStage(nn.Model):
    """Snake1d -> CausalTransposeConv1d matching head of CausalDecoderBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice,
        use_polyphase: bool = True,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.snake = _Snake1d(in_channels)
        self.convtr = VoxCPM2CausalTransposeConv1dStage(
            in_channels,
            out_channels,
            2 * stride,
            stride=stride,
            trim_right=2 * math.ceil(stride / 2) - (stride % 2),
            in_frames=in_frames,
            precision=precision,
            state_slice=state_slice,
            use_polyphase=use_polyphase,
        )
        self.out_len = self.convtr.out_len
        if self.convtr.use_polyphase:
            conv_weight_binding = CheckpointBinding(
                "block.1.weight_norm_fused",
                polyphase_conv_transpose1d_transforms(in_channels, out_channels, 2 * stride, stride),
            )
            conv_bias_binding = CheckpointBinding("block.1.bias", polyphase_bias_transforms(out_channels, stride))
        else:
            conv_weight_binding = CheckpointBinding(
                "block.1.weight_norm_fused",
                (
                    TensorTransform.transpose(1, 0, 2),
                    TensorTransform.take(axis=2, indices=tuple(range(2 * stride - 1, -1, -1))),
                    TensorTransform("reshape", (out_channels, in_channels, 1, 2 * stride)),
                ),
            )
            conv_bias_binding = CheckpointBinding("block.1.bias")
        self.set_checkpoint_bindings(
            {
                "snake.alpha": CheckpointBinding("block.0.alpha"),
                "snake.beta": CheckpointBinding("block.0.snake_beta_safe"),
                "convtr.conv.weight": conv_weight_binding,
                "convtr.conv.bias": conv_bias_binding,
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        return self.convtr.forward(self.snake(x), flat_state)


class VoxCPM2SRCondStage(nn.Model):
    """SampleRateConditionLayer specialized to fixed output sample-rate bucket."""

    def __init__(
        self, cfg: VoxCPM2AudioVAEConfig, *, channels: int, in_frames: int, precision: QuantizationPolicy | None = None
    ) -> None:
        self.cond_type = cfg.cond_type
        self.channels = channels
        self.in_frames = in_frames
        self.cond_out_layer = cfg.cond_out_layer
        idx = (cfg.sr_bucket_index,)
        bindings: dict[str, CheckpointBinding] = {}
        if cfg.cond_type in ("scale_bias", "scale_bias_init"):
            self.scale_vec = nn.Parameter((1, channels, 1))
            self.bias_vec = nn.Parameter((1, channels, 1))
            bindings["scale_vec"] = CheckpointBinding(
                "scale_embed.weight",
                (TensorTransform.take(axis=0, indices=idx), TensorTransform("reshape", (1, channels, 1))),
            )
            bindings["bias_vec"] = CheckpointBinding(
                "bias_embed.weight",
                (TensorTransform.take(axis=0, indices=idx), TensorTransform("reshape", (1, channels, 1))),
            )
        elif cfg.cond_type == "add":
            self.cond_vec = nn.Parameter((1, channels, 1))
            bindings["cond_vec"] = CheckpointBinding(
                "cond_embed.weight",
                (TensorTransform.take(axis=0, indices=idx), TensorTransform("reshape", (1, channels, 1))),
            )
        elif cfg.cond_type == "concat":
            self.cond_vec = nn.Parameter((1, cfg.cond_dim, 1))
            bindings["cond_vec"] = CheckpointBinding(
                "cond_embed.weight",
                (TensorTransform.take(axis=0, indices=idx), TensorTransform("reshape", (1, cfg.cond_dim, 1))),
            )
        else:
            raise ValueError(f"Unsupported cond_type: {cfg.cond_type}")

        self.out_in_dim = channels + cfg.cond_dim if cfg.cond_type == "concat" else channels
        if cfg.cond_out_layer:
            self.out_snake = _Snake1d(self.out_in_dim)
            self.out_conv = nn.Conv2d(
                self.out_in_dim, channels, (1, 1), stride=(1, 1), padding=(0, 0), bias=True, precision=precision
            )
            bindings["out_snake.alpha"] = CheckpointBinding("out_layer.0.alpha")
            bindings["out_snake.beta"] = CheckpointBinding("out_layer.0.snake_beta_safe")
            bindings["out_conv.weight"] = CheckpointBinding(
                "out_layer.1.weight_norm_fused",
                (TensorTransform("reshape", (channels, self.out_in_dim, 1, 1)),),
            )
            bindings["out_conv.bias"] = CheckpointBinding("out_layer.1.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, x: Tensor) -> Tensor:
        if self.cond_type in ("scale_bias", "scale_bias_init"):
            h = add(mul(x, constant(self.scale_vec.value())), constant(self.bias_vec.value()))
        elif self.cond_type == "add":
            h = add(x, constant(self.cond_vec.value()))
        else:
            extra = expand(constant(self.cond_vec.value()), (1, self.out_in_dim - self.channels, self.in_frames))
            h = concat((x, extra), dim=1)
        if self.cond_out_layer:
            h = self.out_snake(h)
            h = reshape(
                self.out_conv(reshape(h, (1, self.out_in_dim, 1, self.in_frames))),
                (1, self.channels, self.in_frames),
            )
        return h


class VoxCPM2ConditionedUpsample(nn.Model):
    """Keep the rate conditioning and the upsampler in a single compiled stage."""

    def __init__(self, index: int, sr: VoxCPM2SRCondStage, up: VoxCPM2DecoderUpsampleStage) -> None:
        self.sr = sr
        self.up = up
        # The two modules live under different checkpoint prefixes.
        sr_bindings = sr.checkpoint_bindings(namespace=f"decoder.sr_cond_model.{index}")
        up_bindings = up.checkpoint_bindings(namespace=f"decoder.model.{index}")
        self.set_checkpoint_bindings(
            {
                **{f"sr.{key}": value for key, value in sr_bindings.items()},
                **{f"up.{key}": value for key, value in up_bindings.items()},
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        return self.up(self.sr(x), flat_state)


class VoxCPM2VAEEncoderEntry(nn.Model):
    """Reshape raw 2D waveform [1, samples] to [1, 1, samples]."""

    def __init__(self, samples: int) -> None:
        self.samples = samples

    def forward(self, audio: Tensor) -> Tensor:
        return reshape(audio, (1, 1, self.samples))


class VoxCPM2VAEEncoderExit(nn.Model):
    """Reshape mu [1, D, T*P] to [1, T, P, D]."""

    def __init__(self, latent_dim: int, patch_chunk_size: int, patch_size: int) -> None:
        self.latent_dim = latent_dim
        self.patch_chunk_size = patch_chunk_size
        self.patch_size = patch_size

    def forward(self, mu: Tensor) -> Tensor:
        reshaped = reshape(mu, (1, self.latent_dim, self.patch_chunk_size, self.patch_size))
        return transpose(reshaped, (0, 2, 3, 1))


class VoxCPM2VAEDecoderExit(nn.Model):
    """Trailing Snake1d -> CausalConv1d(k=7, pad=6) -> tanh for AudioVAE decoder."""

    def __init__(
        self,
        in_channels: int,
        *,
        in_frames: int,
        state_slice: VoxCPM2VAEStateSlice,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.snake = _Snake1d(in_channels)
        self.conv = VoxCPM2CausalConv1dStage(
            in_channels,
            1,
            7,
            stride=1,
            dilation=1,
            groups=1,
            pad_len=6,
            in_frames=in_frames,
            precision=precision,
            state_slice=state_slice,
        )
        self.set_checkpoint_bindings(
            {
                "snake.alpha": CheckpointBinding("snake.alpha"),
                "snake.beta": CheckpointBinding("snake.snake_beta_safe"),
                "conv.conv.weight": CheckpointBinding(
                    "conv.weight_norm_fused",
                    (TensorTransform("reshape", (1, in_channels, 1, 7)),),
                ),
                "conv.conv.bias": CheckpointBinding("conv.bias"),
            }
        )

    def forward(self, x: Tensor, flat_state: Tensor) -> tuple[Tensor, Tensor]:
        out, new_s = self.conv.forward(self.snake(x), flat_state)
        return tanh(out), new_s


class VoxCPM2VAEConcatPair(nn.Model):
    """Concatenate two flat history slices along dim=1."""

    def forward(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        return concat((lhs, rhs), dim=1)


class VoxCPM2VAEConcatFour(nn.Model):
    def forward(self, a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
        return concat((a, b, c, d), dim=1)


def _pack_vae_states(
    builder: GraphBuilder, graph: tir.GraphBuilder, states: list[tir.TensorHandle]
) -> tir.TensorHandle:
    acc = list(states)
    pair_stage = builder.stage(VoxCPM2VAEConcatPair(), prefix="")
    four_stage = builder.stage(VoxCPM2VAEConcatFour(), prefix="")
    while len(acc) > 1:
        nxt: list[tir.TensorHandle] = []
        count = len(acc) // 4 * 4
        for i in range(0, count, 4):
            nxt.append(graph.call(four_stage, acc[i], acc[i + 1], acc[i + 2], acc[i + 3]))
        if len(acc) - count >= 2:
            nxt.append(graph.call(pair_stage, acc[count], acc[count + 1]))
        if len(acc) % 2:
            nxt.append(acc[-1])
        acc = nxt
    return acc[0]


def build_voxcpm2_vae_encoder(
    cfg: VoxCPM2AudioVAEConfig,
    *,
    patch_size: int,
    patch_chunk_size: int,
    graph_name: str,
    head_bits: int = 8,
) -> ComponentGraph:
    """Build native stateful AudioVAE encoder Craft graph matching ``XHAudioVAEEncoder``."""
    state_specs = compute_vae_encoder_state_specs(cfg)
    total_state = sum(s.numel for s in state_specs)
    samples = patch_chunk_size * patch_size * cfg.chunk_size
    frames_out = patch_chunk_size * patch_size
    inputs = {"audio": tir.TensorSpec((1, samples)), "state_0": tir.TensorSpec((1, total_state))}
    outputs = {
        "audio_feat": tir.TensorSpec((1, patch_chunk_size, patch_size, cfg.latent_dim)),
        "new_state_0": tir.TensorSpec((1, total_state)),
    }

    precision = _AUDIO_W8A16 if head_bits == 8 else None
    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    audio, state_0 = graph.inputs

    entry = builder.stage(VoxCPM2VAEEncoderEntry(samples), prefix="")
    h = graph.call(entry, audio)
    frames = samples
    d_model = cfg.encoder_dim
    cursor = 0
    new_states = []

    stem = builder.stage(
        VoxCPM2CausalConv1dStage(
            1,
            d_model,
            7,
            stride=1,
            dilation=1,
            groups=1,
            pad_len=6,
            in_frames=frames,
            precision=precision,
            state_slice=state_specs[cursor],
        ),
        prefix="encoder.block.0",
    )
    h, s = graph.call(stem, h, state_0, outputs=2)
    new_states.append(s)
    cursor += 1

    for idx, stride in enumerate(cfg.encoder_rates):
        out_dim = d_model * 2
        groups = d_model if cfg.depthwise else 1
        for unit_idx, dilation in enumerate((1, 3, 9)):
            unit = builder.stage(
                VoxCPM2ResidualUnitStage(
                    d_model,
                    dilation=dilation,
                    groups=groups,
                    in_frames=frames,
                    precision=precision,
                    state_slice=state_specs[cursor],
                ),
                prefix=f"encoder.block.{idx + 1}.block.{unit_idx}",
            )
            h, s = graph.call(unit, h, state_0, outputs=2)
            new_states.append(s)
            cursor += 1
        down = builder.stage(
            VoxCPM2EncoderDownsampleStage(
                d_model, out_dim, stride=stride, in_frames=frames, precision=precision, state_slice=state_specs[cursor]
            ),
            prefix=f"encoder.block.{idx + 1}",
        )
        h, s = graph.call(down, h, state_0, outputs=2)
        new_states.append(s)
        cursor += 1
        frames //= stride
        d_model = out_dim

    fc_mu = builder.stage(
        VoxCPM2CausalConv1dStage(
            d_model,
            cfg.latent_dim,
            3,
            stride=1,
            dilation=1,
            groups=1,
            pad_len=2,
            in_frames=frames,
            precision=precision,
            state_slice=state_specs[cursor],
        ),
        prefix="encoder.fc_mu",
    )
    h, s = graph.call(fc_mu, h, state_0, outputs=2)
    new_states.append(s)
    cursor += 1
    assert cursor == len(state_specs) and frames == frames_out

    exit_stage = builder.stage(VoxCPM2VAEEncoderExit(cfg.latent_dim, patch_chunk_size, patch_size), prefix="")
    audio_feat = graph.call(exit_stage, h)
    new_state_0 = _pack_vae_states(builder, graph, new_states)
    return builder.finish(
        graph_name,
        "audio_vae_encoder",
        graph.build({"audio_feat": audio_feat, "new_state_0": new_state_0}),
        inputs,
        outputs,
    )


def _bind_decoder_exit(
    cfg: VoxCPM2AudioVAEConfig,
    out_dim: int,
    final_idx: int,
    frames: int,
    slice_spec: VoxCPM2VAEStateSlice,
    precision: QuantizationPolicy | None,
) -> VoxCPM2VAEDecoderExit:
    stage = VoxCPM2VAEDecoderExit(out_dim, in_frames=frames, state_slice=slice_spec, precision=precision)
    stage.set_checkpoint_bindings(
        {
            "snake.alpha": CheckpointBinding(f"model.{final_idx - 1}.alpha"),
            "snake.beta": CheckpointBinding(f"model.{final_idx - 1}.snake_beta_safe"),
            "conv.conv.weight": CheckpointBinding(
                f"model.{final_idx}.weight_norm_fused",
                (TensorTransform("reshape", (1, out_dim, 1, 7)),),
            ),
            "conv.conv.bias": CheckpointBinding(f"model.{final_idx}.bias"),
        }
    )
    return stage


def build_voxcpm2_vae_decoder(
    cfg: VoxCPM2AudioVAEConfig,
    *,
    latent_chunk_size: int,
    graph_name: str,
    head_bits: int = 8,
    use_polyphase: bool = True,
) -> ComponentGraph:
    """Build native stateful AudioVAE decoder Craft graph matching ``XHAudioVAEStreamDecoder``."""
    state_specs = compute_vae_decoder_state_specs(cfg)
    total_state = sum(s.numel for s in state_specs)
    out_samples = latent_chunk_size * cfg.decode_chunk_size
    inputs = {
        "latent": tir.TensorSpec((1, cfg.latent_dim, latent_chunk_size)),
        "state_0": tir.TensorSpec((1, total_state)),
    }
    outputs = {
        "wav": tir.TensorSpec((1, 1, out_samples)),
        "new_state_0": tir.TensorSpec((1, total_state)),
    }

    precision = _AUDIO_W8A16 if head_bits == 8 else None
    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    h, state_0 = graph.inputs
    frames = latent_chunk_size
    cursor = 0
    new_states = []

    if cfg.depthwise:
        stem0 = builder.stage(
            VoxCPM2CausalConv1dStage(
                cfg.latent_dim,
                cfg.latent_dim,
                7,
                stride=1,
                dilation=1,
                groups=cfg.latent_dim,
                pad_len=6,
                in_frames=frames,
                precision=precision,
                state_slice=state_specs[cursor],
            ),
            prefix="decoder.model.0",
        )
        h, s = graph.call(stem0, h, state_0, outputs=2)
        new_states.append(s)
        cursor += 1
        stem1 = builder.stage(
            VoxCPM2StatelessPointwiseStage(cfg.latent_dim, cfg.decoder_dim, in_frames=frames, precision=precision),
            prefix="decoder.model.1",
        )
        h = graph.call(stem1, h)
        block_start = 2
    else:
        stem0 = builder.stage(
            VoxCPM2CausalConv1dStage(
                cfg.latent_dim,
                cfg.decoder_dim,
                7,
                stride=1,
                dilation=1,
                groups=1,
                pad_len=6,
                in_frames=frames,
                precision=precision,
                state_slice=state_specs[cursor],
            ),
            prefix="decoder.model.0",
        )
        h, s = graph.call(stem0, h, state_0, outputs=2)
        new_states.append(s)
        cursor += 1
        block_start = 1

    out_dim = cfg.decoder_dim
    for idx, stride in enumerate(cfg.decoder_rates):
        in_dim = cfg.decoder_dim // (2**idx)
        out_dim = cfg.decoder_dim // (2 ** (idx + 1))
        upsample = VoxCPM2DecoderUpsampleStage(
            in_dim,
            out_dim,
            stride=stride,
            in_frames=frames,
            precision=precision,
            state_slice=state_specs[cursor],
            use_polyphase=use_polyphase,
        )
        if cfg.sr_bin_boundaries is not None:
            sr = VoxCPM2SRCondStage(cfg, channels=in_dim, in_frames=frames, precision=precision)
            upsample = VoxCPM2ConditionedUpsample(block_start + idx, sr, upsample)
        up = builder.stage(upsample, prefix=f"decoder.model.{block_start + idx}")
        h, s = graph.call(up, h, state_0, outputs=2)
        new_states.append(s)
        cursor += 1
        frames *= stride

        groups = out_dim if cfg.depthwise else 1
        for unit_idx, dilation in enumerate((1, 3, 9)):
            unit = builder.stage(
                VoxCPM2ResidualUnitStage(
                    out_dim,
                    dilation=dilation,
                    groups=groups,
                    in_frames=frames,
                    precision=precision,
                    state_slice=state_specs[cursor],
                ),
                prefix=f"decoder.model.{block_start + idx}.block.{2 + unit_idx}",
            )
            h, s = graph.call(unit, h, state_0, outputs=2)
            new_states.append(s)
            cursor += 1

    final_idx = block_start + len(cfg.decoder_rates) + 1
    exit_stage = builder.stage(
        _bind_decoder_exit(cfg, out_dim, final_idx, frames, state_specs[cursor], precision),
        prefix="decoder",
    )
    wav, s = graph.call(exit_stage, h, state_0, outputs=2)
    new_states.append(s)
    cursor += 1
    assert cursor == len(state_specs) and frames == out_samples

    new_state_0 = _pack_vae_states(builder, graph, new_states)
    return builder.finish(
        graph_name,
        "audio_vae_decoder",
        graph.build({"wav": wav, "new_state_0": new_state_0}),
        inputs,
        outputs,
    )
