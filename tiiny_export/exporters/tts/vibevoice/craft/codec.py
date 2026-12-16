"""Craft streaming codec, connector, and speech-feedback graphs for VibeVoice."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    constant,
    gelu,
    mul,
    nn,
    pad,
    reshape,
    squeeze,
    transpose,
    unsqueeze,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    polyphase_bias_transforms,
    polyphase_conv_transpose1d_transforms,
    unpack_polyphase_conv1d,
)

from .config import VibeVoiceCodecConfig, streaming_conv_spec


def _codec_linear(in_features: int, out_features: int, *, bias: bool, bits: int) -> nn.Linear:
    # Feedback features are reused by the next language step. A16 keeps their error small under INT8.
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=16 if bits == 8 else 8))
    return nn.Linear(in_features, out_features, bias=bias, bits=bits, precision=precision)


def _conv_precision(bits: int, groups: int = 1) -> QuantizationPolicy | None:
    if bits != 8 or groups != 1:
        return None
    return QuantizationPolicy(weights=WeightQuantization(bits=8), activations=ActivationQuantization(bits=16))


class _FrameProjection(nn.Module):
    """Apply a per-frame FFN projection to the logical channel width."""

    def __init__(self, ci: int, co: int, *, bias: bool, bits: int) -> None:
        self.packed = bits == 8 and ci % 64 != 0
        self.transforms = ()
        if self.packed:
            # The NHWC pointwise cast packs the 32-channel tail without a materialized activation pad.
            self.proj = nn.Conv2d(ci, co, (1, 1), layout="NHWC", bias=bias, precision=_conv_precision(bits))
            self.transforms = (TensorTransform("reshape", (co, ci, 1, 1)),)
        elif ci % 64 == 0:
            self.proj = _codec_linear(ci, co, bias=bias, bits=bits)
        else:
            # Preserve the existing non-INT8 profile.
            self.proj = nn.Linear(ci, co, bias=bias, precision=None)

    def forward(self, x: Tensor) -> Tensor:
        if self.packed:
            return squeeze(self.proj(unsqueeze(x, dim=1)), dim=1)
        return self.proj(x)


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


class VibeVoiceConnectorStage(nn.Model):
    """Acoustic or semantic SpeechConnector (fc1 -> RMSNorm -> fc2)."""

    def __init__(self, input_dim: int, hidden_size: int, *, bits: int) -> None:
        self.fc1 = _codec_linear(input_dim, hidden_size, bias=True, bits=bits)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.fc2 = _codec_linear(hidden_size, hidden_size, bias=True, bits=bits)

    def forward(self, features: Tensor) -> Tensor:
        return self.fc2(self.norm(self.fc1(features)))


def _join_history(
    features: Tensor, history: Tensor, frames: int, total_len: int, *, channels_last: bool
) -> tuple[Tensor, Tensor]:
    # The runtime always carries [batch, channels, time] between chunks.
    if channels_last:
        joined = concat((transpose(history, (0, 2, 1)), features), dim=1)
        return joined, transpose(Slice(1, frames, total_len)(joined), (0, 2, 1))
    joined = concat((history, features), dim=2)
    return joined, Slice(2, frames, total_len)(joined)


class VibeVoiceStreamingConvStage(nn.Model):
    """Causal streaming SConv1d stage lowered as valid 2D (1 x eff_K) conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int,
        groups: int,
        bias: bool,
        in_frames: int,
        bits: int,
        weight_suffix: str,
        bias_suffix: str,
        input_channels_last: bool = False,
        output_channels_last: bool = False,
    ) -> None:
        eff_kernel, extra_pad, context = streaming_conv_spec(in_channels, out_channels, kernel_size, stride, groups)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_frames = in_frames
        self.context = context
        self.total_len = context + in_frames
        self.input_channels_last = input_channels_last
        self.output_channels_last = output_channels_last
        self.channels_last = input_channels_last or output_channels_last
        self.out_len = (self.total_len - eff_kernel) // stride + 1
        if self.out_len <= 0:
            raise ValueError("Streaming convolution produces empty output")

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, eff_kernel),
            stride=(1, stride),
            padding=(0, 0),
            groups=groups,
            bias=bias,
            layout="NHWC" if self.channels_last else "NCHW",
            precision=_conv_precision(bits, groups),
        )
        weight_transforms: list[TensorTransform] = []
        if extra_pad > 0:
            weight_transforms.append(TensorTransform.pad(axis=2, before=extra_pad))
        weight_transforms.append(TensorTransform("reshape", (out_channels, in_channels // groups, 1, eff_kernel)))
        bindings: dict[str, CheckpointBinding] = {
            "conv.weight": CheckpointBinding(weight_suffix, tuple(weight_transforms)),
        }
        if bias:
            bindings["conv.bias"] = CheckpointBinding(bias_suffix)
        self.set_checkpoint_bindings(bindings)

    def forward(self, features: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        if self.channels_last and not self.input_channels_last:
            features = transpose(features, (0, 2, 1))
        joined, new_history = _join_history(
            features, history, self.in_frames, self.total_len, channels_last=self.channels_last
        )
        if self.channels_last:
            out = self.conv(reshape(joined, (1, 1, self.total_len, self.in_channels)))
            out = reshape(out, (1, self.out_len, self.out_channels))
            if not self.output_channels_last:
                out = transpose(out, (0, 2, 1))
            return out, new_history
        out = self.conv(reshape(joined, (1, self.in_channels, 1, self.total_len)))
        return reshape(out, (1, self.out_channels, self.out_len)), new_history


class VibeVoiceStreamingTransposeStage(nn.Model):
    """Causal streaming SConvTranspose1d stage lowered via polyphase Conv2d (or fallback)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int,
        bias: bool,
        in_frames: int,
        bits: int,
        weight_suffix: str,
        bias_suffix: str,
        use_polyphase: bool = True,
        channels_last: bool = False,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_frames = in_frames
        self.stride = stride
        self.context = (kernel_size - stride + stride - 1) // stride
        self.total_len = self.context + in_frames
        start = self.context * stride
        end = start + in_frames * stride
        raw_len = (self.total_len - 1) * stride + kernel_size
        self.out_len = in_frames * stride
        sub_kernel = kernel_size // stride
        self.use_polyphase = bool(
            use_polyphase
            and kernel_size % stride == 0
            and start == (sub_kernel - 1) * stride
            and end == raw_len - (kernel_size - stride)
        )
        self.channels_last = channels_last
        if channels_last and not self.use_polyphase:
            raise ValueError("Channel-last upsampling requires a polyphase convolution")

        if self.use_polyphase:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels * stride,
                (1, sub_kernel),
                stride=(1, 1),
                padding=(0, 0),
                bias=bias,
                layout="NHWC" if channels_last else "NCHW",
                precision=_conv_precision(bits),
            )
            if channels_last:
                # Store rows in [phase, channel] order so unpacking only changes the shape.
                transforms = (
                    TensorTransform("reshape", (in_channels, out_channels, sub_kernel, stride)),
                    TensorTransform.take(axis=2, indices=tuple(range(sub_kernel - 1, -1, -1))),
                    TensorTransform.transpose(3, 1, 0, 2),
                    TensorTransform("reshape", (out_channels * stride, in_channels, 1, sub_kernel)),
                )
            else:
                transforms = polyphase_conv_transpose1d_transforms(in_channels, out_channels, kernel_size, stride)
            bindings = {"conv.weight": CheckpointBinding(weight_suffix, transforms)}
            if bias:
                bias_transforms = (
                    (TensorTransform.take(axis=0, indices=tuple(range(out_channels)) * stride),)
                    if channels_last
                    else polyphase_bias_transforms(out_channels, stride)
                )
                bindings["conv.bias"] = CheckpointBinding(bias_suffix, bias_transforms)
            self.set_checkpoint_bindings(bindings)
            return

        self.pad_left = (kernel_size - 1) - start
        self.pad_right = (kernel_size - 1) - (raw_len - end)
        self.need_post_slice = self.pad_left < 0 or self.pad_right < 0
        if self.need_post_slice:
            self.pad_left = kernel_size - 1
            self.pad_right = kernel_size - 1
            self.conv_out_len = raw_len
        else:
            self.conv_out_len = in_frames * stride
        self.slice_start = start
        self.slice_end = end

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, kernel_size),
            stride=(1, 1),
            padding=(0, 0),
            bias=bias,
            precision=_conv_precision(bits),
        )
        bindings = {
            "conv.weight": CheckpointBinding(
                weight_suffix,
                (
                    TensorTransform.transpose(1, 0, 2),
                    TensorTransform.take(axis=2, indices=tuple(range(kernel_size - 1, -1, -1))),
                    TensorTransform("reshape", (out_channels, in_channels, 1, kernel_size)),
                ),
            ),
        }
        if bias:
            bindings["conv.bias"] = CheckpointBinding(bias_suffix)
        self.set_checkpoint_bindings(bindings)

    def forward(self, features: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        if self.channels_last and self.in_frames == 1:
            features = transpose(features, (0, 2, 1))
        joined, new_history = _join_history(
            features, history, self.in_frames, self.total_len, channels_last=self.channels_last
        )
        if self.channels_last:
            packed = self.conv(reshape(joined, (1, 1, self.total_len, self.in_channels)))
            return reshape(packed, (1, self.out_len, self.out_channels)), new_history
        if self.use_polyphase:
            packed = self.conv(reshape(joined, (1, self.in_channels, 1, self.total_len)))
            out = unpack_polyphase_conv1d(
                packed,
                batch=1,
                out_channels=self.out_channels,
                conv_len=self.in_frames,
                stride=self.stride,
            )
            return out, new_history

        spaced = _zero_interleave_1d(
            joined, batch=1, channels=self.in_channels, length=self.total_len, stride=self.stride
        )
        if self.pad_left > 0 or self.pad_right > 0:
            spaced = pad(spaced, (self.pad_left, self.pad_right))
        out = reshape(self.conv(spaced), (1, self.out_channels, self.conv_out_len))
        if self.need_post_slice:
            out = Slice(2, self.slice_start, self.slice_end)(out)
        return out, new_history


def _make_conv_norm(cfg: VibeVoiceCodecConfig, dim: int) -> nn.RMSNorm | nn.LayerNorm:
    if cfg.layernorm == "RMSNorm":
        if not cfg.layernorm_elementwise_affine:
            raise ValueError("Craft streaming codec currently requires elementwise_affine RMSNorm")
        return nn.RMSNorm(dim, eps=cfg.layernorm_eps)
    return nn.LayerNorm(
        dim,
        eps=cfg.layernorm_eps,
        elementwise_affine=cfg.layernorm_elementwise_affine,
        bias=cfg.layernorm_elementwise_affine,
    )


class VibeVoiceStreamingBlockStage(nn.Model):
    """Streaming Block1D: Norm + causal StreamingConv mixer + gamma + Norm + GELU FFN + ffn_gamma."""

    def __init__(
        self,
        cfg: VibeVoiceCodecConfig,
        dim: int,
        *,
        frames: int,
        bits: int,
        channels_last: bool = False,
    ) -> None:
        self.dim = dim
        self.frames = frames
        self.channels_last = channels_last
        self.has_gamma = cfg.layer_scale_init_value > 0
        groups = dim if cfg.mixer_layer == "depthwise_conv" else 1

        self.norm = _make_conv_norm(cfg, dim)
        self.mixer = VibeVoiceStreamingConvStage(
            dim,
            dim,
            7,
            stride=1,
            groups=groups,
            bias=cfg.conv_bias,
            in_frames=frames,
            bits=bits,
            weight_suffix="conv.conv.conv.weight",
            bias_suffix="conv.conv.conv.bias",
            input_channels_last=channels_last,
            output_channels_last=channels_last,
        )
        self.ffn_norm = _make_conv_norm(cfg, dim)
        ffn_dim = cfg.ffn_expansion * dim
        self.linear1 = _FrameProjection(dim, ffn_dim, bias=cfg.conv_bias, bits=bits)
        self.linear2 = _FrameProjection(ffn_dim, dim, bias=cfg.conv_bias, bits=bits)

        bindings: dict[str, CheckpointBinding] = {
            "linear1.proj.weight": CheckpointBinding("ffn.linear1.weight", self.linear1.transforms),
            "linear2.proj.weight": CheckpointBinding("ffn.linear2.weight", self.linear2.transforms),
        }
        if cfg.conv_bias:
            bindings["linear1.proj.bias"] = CheckpointBinding("ffn.linear1.bias")
            bindings["linear2.proj.bias"] = CheckpointBinding("ffn.linear2.bias")
        if self.has_gamma:
            shape = (1, 1, dim) if channels_last else (1, dim, 1)
            self.gamma = nn.Parameter(shape)
            self.ffn_gamma = nn.Parameter(shape)
            bindings["gamma"] = CheckpointBinding("gamma", (TensorTransform("reshape", shape),))
            bindings["ffn_gamma"] = CheckpointBinding("ffn_gamma", (TensorTransform("reshape", shape),))
        self.set_checkpoint_bindings(bindings)

    def forward(self, features: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm(features if self.channels_last else transpose(features, (0, 2, 1)))
        if not self.channels_last:
            normed = transpose(normed, (0, 2, 1))
        mixed, new_history = self.mixer.forward(normed, history)
        if self.has_gamma:
            mixed = mul(mixed, constant(self.gamma.value()))
        features = add(features, mixed)

        ffn_in = self.ffn_norm(features if self.channels_last else transpose(features, (0, 2, 1)))
        update = self.linear2.forward(gelu(self.linear1.forward(ffn_in), approximate=False))
        if not self.channels_last:
            update = transpose(update, (0, 2, 1))
        if self.has_gamma:
            update = mul(update, constant(self.ffn_gamma.value()))
        return add(features, update), new_history


class VibeVoiceStreamingBlockGroup(nn.ModuleList):
    """Run the three blocks at one resolution with independent causal histories."""

    def __init__(self, cfg: VibeVoiceCodecConfig, dim: int, *, frames: int, bits: int) -> None:
        super().__init__(
            VibeVoiceStreamingBlockStage(cfg, dim, frames=frames, bits=bits, channels_last=True) for _ in range(3)
        )

    def forward(
        self, features: Tensor, history0: Tensor, history1: Tensor, history2: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        features, state0 = self[0].forward(features, history0)
        features, state1 = self[1].forward(features, history1)
        features, state2 = self[2].forward(features, history2)
        return features, state0, state1, state2


class VibeVoiceCodecNormStage(nn.Model):
    """Normalize the channel axis when the codec uses a final norm."""

    def __init__(self, cfg: VibeVoiceCodecConfig, dim: int, *, channels_last: bool = False) -> None:
        self.norm = _make_conv_norm(cfg, dim)
        self.channels_last = channels_last

    def forward(self, features: Tensor) -> Tensor:
        if self.channels_last:
            return self.norm(features)
        return transpose(self.norm(transpose(features, (0, 2, 1))), (0, 2, 1))


class VibeVoiceFeedbackMergeStage(nn.Model):
    """Trailing SpeechFeedback merge: transpose semantic latents, run both connectors, and sum."""

    def __init__(self, semantic_dim: int, acoustic_dim: int, hidden_size: int, *, bits: int) -> None:
        self.semantic_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.semantic_fc1 = _codec_linear(semantic_dim, hidden_size, bias=True, bits=bits)
        self.semantic_fc2 = _codec_linear(hidden_size, hidden_size, bias=True, bits=bits)
        self.acoustic_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.acoustic_fc1 = _codec_linear(acoustic_dim, hidden_size, bias=True, bits=bits)
        self.acoustic_fc2 = _codec_linear(hidden_size, hidden_size, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "semantic_fc1.weight": CheckpointBinding("model.semantic_connector.fc1.weight", absolute=True),
                "semantic_fc1.bias": CheckpointBinding("model.semantic_connector.fc1.bias", absolute=True),
                "semantic_norm.weight": CheckpointBinding("model.semantic_connector.norm.weight", absolute=True),
                "semantic_fc2.weight": CheckpointBinding("model.semantic_connector.fc2.weight", absolute=True),
                "semantic_fc2.bias": CheckpointBinding("model.semantic_connector.fc2.bias", absolute=True),
                "acoustic_fc1.weight": CheckpointBinding("model.acoustic_connector.fc1.weight", absolute=True),
                "acoustic_fc1.bias": CheckpointBinding("model.acoustic_connector.fc1.bias", absolute=True),
                "acoustic_norm.weight": CheckpointBinding("model.acoustic_connector.norm.weight", absolute=True),
                "acoustic_fc2.weight": CheckpointBinding("model.acoustic_connector.fc2.weight", absolute=True),
                "acoustic_fc2.bias": CheckpointBinding("model.acoustic_connector.fc2.bias", absolute=True),
            }
        )

    def forward(self, semantic_latents: Tensor, speech: Tensor) -> Tensor:
        sem_feat = transpose(semantic_latents, (0, 2, 1))
        sem_emb = self.semantic_fc2(self.semantic_norm(self.semantic_fc1(sem_feat)))
        aco_emb = self.acoustic_fc2(self.acoustic_norm(self.acoustic_fc1(speech)))
        return add(aco_emb, sem_emb)


def _schedule_streaming_codec(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    cfg: VibeVoiceCodecConfig,
    features,
    state_nodes: list,
    *,
    checkpoint_prefix: str,
    chunk_frames: int,
    bits: int,
    use_polyphase: bool = True,
):
    num_stages = len(cfg.depths)
    frames = chunk_frames if cfg.is_decoder else chunk_frames * cfg.hop_length
    sampling_attr = "upsample_layers" if cfg.is_decoder else "downsample_layers"
    use_channels_last = bits == 8 and (not cfg.is_decoder or use_polyphase)
    channels_last = False
    in_ch = cfg.dimension if cfg.is_decoder else cfg.channels
    state_cursor = 0
    new_states = []
    hidden = features
    for stage_idx, depth in enumerate(cfg.depths):
        scale = num_stages - 1 - stage_idx if cfg.is_decoder else stage_idx
        stage_dim = cfg.n_filters * (2**scale)
        ratio = cfg.ratios[stage_idx - 1] if stage_idx else 1
        next_frames = frames * ratio if cfg.is_decoder else frames // ratio
        # At a single frame the channel-first schedule preserves the original cached values.
        next_channels_last = use_channels_last and next_frames > 1
        if stage_idx and cfg.is_decoder:
            sampler = VibeVoiceStreamingTransposeStage(
                in_ch,
                stage_dim,
                ratio * 2,
                stride=ratio,
                bias=cfg.conv_bias,
                in_frames=frames,
                bits=bits,
                weight_suffix="convtr.convtr.weight",
                bias_suffix="convtr.convtr.bias",
                use_polyphase=use_polyphase,
                channels_last=next_channels_last,
            )
        else:
            sampler = VibeVoiceStreamingConvStage(
                in_ch,
                stage_dim,
                ratio * 2 if stage_idx else cfg.kernel_size,
                stride=ratio,
                groups=1,
                bias=cfg.conv_bias,
                in_frames=frames,
                bits=bits,
                weight_suffix="conv.conv.weight",
                bias_suffix="conv.conv.bias",
                input_channels_last=channels_last,
                output_channels_last=next_channels_last,
            )
        samp_stage = builder.stage(sampler, prefix=f"{checkpoint_prefix}.{sampling_attr}.{stage_idx}.0")
        hidden, new_s = graph.call(samp_stage, hidden, state_nodes[state_cursor], outputs=2)
        new_states.append(new_s)
        state_cursor += 1
        frames, in_ch, channels_last = next_frames, stage_dim, next_channels_last

        stage_prefix = f"{checkpoint_prefix}.stages.{stage_idx}"
        if channels_last and depth == 3 and stage_dim <= 256:
            group = builder.stage(
                VibeVoiceStreamingBlockGroup(cfg, stage_dim, frames=frames, bits=bits), prefix=stage_prefix
            )
            hidden, state0, state1, state2 = graph.call(
                group, hidden, *state_nodes[state_cursor : state_cursor + 3], outputs=4
            )
            new_states.extend((state0, state1, state2))
            state_cursor += 3
            continue

        for block_idx in range(depth):
            block_stage = builder.stage(
                VibeVoiceStreamingBlockStage(cfg, stage_dim, frames=frames, bits=bits, channels_last=channels_last),
                prefix=f"{stage_prefix}.{block_idx}",
            )
            hidden, new_s = graph.call(block_stage, hidden, state_nodes[state_cursor], outputs=2)
            new_states.append(new_s)
            state_cursor += 1

    final_dim = cfg.n_filters if cfg.is_decoder else cfg.n_filters * (2 ** (num_stages - 1))
    if not cfg.disable_last_norm:
        norm_stage = builder.stage(
            VibeVoiceCodecNormStage(cfg, final_dim, channels_last=channels_last), prefix=checkpoint_prefix
        )
        hidden = graph.call(norm_stage, hidden)

    head_out_ch = cfg.channels if cfg.is_decoder else cfg.dimension
    head_stage = builder.stage(
        VibeVoiceStreamingConvStage(
            final_dim,
            head_out_ch,
            cfg.last_kernel_size,
            stride=1,
            groups=1,
            bias=cfg.conv_bias,
            in_frames=frames,
            bits=bits,
            weight_suffix="conv.conv.weight",
            bias_suffix="conv.conv.bias",
            input_channels_last=channels_last,
        ),
        prefix=f"{checkpoint_prefix}.head",
    )
    hidden, new_s = graph.call(head_stage, hidden, state_nodes[state_cursor], outputs=2)
    new_states.append(new_s)
    return hidden, new_states, frames


def build_vibevoice_connector(
    input_dim: int,
    hidden_size: int,
    *,
    checkpoint_prefix: str = "model.acoustic_connector",
    component: str = "acoustic_connector",
    graph_name: str = "acoustic_connector_1",
    bits: int = 8,
) -> ComponentGraph:
    """Build native Craft graph for VibeVoice SpeechConnector."""
    inputs = {"features": tir.TensorSpec((1, 1, input_dim))}
    outputs = {"output": tir.TensorSpec((1, 1, hidden_size))}
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    stage = builder.stage(VibeVoiceConnectorStage(input_dim, hidden_size, bits=bits), prefix=checkpoint_prefix)
    out = graph.call(stage, graph.input("features"))
    return builder.finish(graph_name, component, graph.build({"output": out}), inputs, outputs)


def build_vibevoice_streaming_codec(
    cfg: VibeVoiceCodecConfig,
    *,
    checkpoint_prefix: str,
    component: str,
    graph_name: str,
    chunk_frames: int = 1,
    bits: int = 8,
    use_polyphase: bool = True,
) -> tuple[ComponentGraph, list[list[int]]]:
    """Build causal streaming codec encoder or decoder Craft graph + ordered state_shapes."""
    from .config import compute_codec_state_shapes

    state_shapes = compute_codec_state_shapes(cfg)
    in_frames = chunk_frames if cfg.is_decoder else chunk_frames * cfg.hop_length
    in_channels = cfg.dimension if cfg.is_decoder else cfg.channels
    inputs: dict[str, tir.TensorSpec] = {"features": tir.TensorSpec((1, in_channels, in_frames))}
    for idx, shape in enumerate(state_shapes):
        inputs[f"state_{idx}"] = tir.TensorSpec(tuple(shape))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    feat_node = graph.input("features")
    state_nodes = [graph.input(f"state_{idx}") for idx in range(len(state_shapes))]

    out_node, new_states, out_frames = _schedule_streaming_codec(
        builder,
        graph,
        cfg,
        feat_node,
        state_nodes,
        checkpoint_prefix=checkpoint_prefix,
        chunk_frames=chunk_frames,
        bits=bits,
        use_polyphase=use_polyphase,
    )
    out_channels = cfg.channels if cfg.is_decoder else cfg.dimension
    outputs: dict[str, tir.TensorSpec] = {"output": tir.TensorSpec((1, out_channels, out_frames))}
    output_map = {"output": out_node}
    for idx, (shape, node) in enumerate(zip(state_shapes, new_states, strict=True)):
        name = f"new_state_{idx}"
        outputs[name] = tir.TensorSpec(tuple(shape))
        output_map[name] = node
    return builder.finish(graph_name, component, graph.build(output_map), inputs, outputs), state_shapes


def build_vibevoice_speech_feedback(
    sem_cfg: VibeVoiceCodecConfig,
    *,
    hidden_size: int,
    acoustic_vae_dim: int = 64,
    component: str = "speech_feedback",
    graph_name: str = "speech_feedback_1",
    chunk_frames: int = 1,
    bits: int = 8,
) -> tuple[ComponentGraph, list[list[int]]]:
    """Build fused SpeechFeedback Craft graph (semantic encoder + semantic/acoustic connectors + sum)."""
    from .config import compute_codec_state_shapes

    if sem_cfg.is_decoder:
        raise ValueError("SpeechFeedback requires semantic encoder config")
    state_shapes = compute_codec_state_shapes(sem_cfg)
    in_frames = chunk_frames * sem_cfg.hop_length
    inputs: dict[str, tir.TensorSpec] = {
        "features": tir.TensorSpec((1, sem_cfg.channels, in_frames)),
        "speech": tir.TensorSpec((1, 1, acoustic_vae_dim)),
    }
    for idx, shape in enumerate(state_shapes):
        inputs[f"state_{idx}"] = tir.TensorSpec(tuple(shape))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    feat_node = graph.input("features")
    speech_node = graph.input("speech")
    state_nodes = [graph.input(f"state_{idx}") for idx in range(len(state_shapes))]

    sem_latents, new_states, _ = _schedule_streaming_codec(
        builder,
        graph,
        sem_cfg,
        feat_node,
        state_nodes,
        checkpoint_prefix="model.semantic_tokenizer.encoder",
        chunk_frames=chunk_frames,
        bits=bits,
    )
    merge_stage = builder.stage(
        VibeVoiceFeedbackMergeStage(sem_cfg.dimension, acoustic_vae_dim, hidden_size, bits=bits),
        prefix="",
    )
    output_node = graph.call(merge_stage, sem_latents, speech_node)

    outputs: dict[str, tir.TensorSpec] = {"output": tir.TensorSpec((1, 1, hidden_size))}
    output_map = {"output": output_node}
    for idx, (shape, node) in enumerate(zip(state_shapes, new_states, strict=True)):
        name = f"new_state_{idx}"
        outputs[name] = tir.TensorSpec(tuple(shape))
        output_map[name] = node
    return builder.finish(graph_name, component, graph.build(output_map), inputs, outputs), state_shapes
