"""Dynamic active-prefix MOSS Image DiT with windowed QKV/FFN and HMFP8 KV attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    full,
    gather,
    greater,
    mul,
    nn,
    reshape,
    silu,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR, ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers
from tiiny_export.exporters.image_gen.moss_image.craft.transformer import (
    MOSSRopeAxisTable,
    TransformerConfig,
    _situ,
)


class MOSSTimeMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.time_in = nn.Linear(config.freq_dim, config.dim, bits=bits, bias=True)
        self.time_out = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.shared_block_modulation = nn.Linear(config.dim, 6 * config.dim, bits=bits, bias=True)
        self.video_head_modulation = nn.Linear(config.dim, 2 * config.dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_embedding.0.weight"),
                "time_in.bias": CheckpointBinding("time_embedding.0.bias"),
                "time_out.weight": CheckpointBinding("time_embedding.2.weight"),
                "time_out.bias": CheckpointBinding("time_embedding.2.bias"),
            }
        )

    def forward(self, time_features: Tensor) -> tuple[Tensor, Tensor]:
        time = self.time_out(silu(self.time_in(time_features)))
        modulation = reshape(self.shared_block_modulation(time), (1, 6, self.dim))
        head = reshape(self.video_head_modulation(time), (1, 2, self.dim))
        return modulation, head


class MOSSRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        max_text: int,
        max_h: int,
        max_w: int,
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.head_dim
        axis_lengths = (1, max_text + 1, 2 * max_h - 1, 2 * max_w - 1)
        for axis, length in enumerate(axis_lengths):
            setattr(
                self,
                f"rope_cos_{axis}",
                DerivedConstant(
                    f"transformer.rope.cos_{axis}",
                    (length, config.num_bands),
                    "float16",
                    MOSSRopeAxisTable(axis, max_text, max_h, max_w, config.num_bands, config.rope_base, False),
                ),
            )
            setattr(
                self,
                f"rope_sin_{axis}",
                DerivedConstant(
                    f"transformer.rope.sin_{axis}",
                    (length, config.num_bands),
                    "float16",
                    MOSSRopeAxisTable(axis, max_text, max_h, max_w, config.num_bands, config.rope_base, True),
                ),
            )

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        idx0 = reshape(Slice(-1, 0, 1)(position_ids), (self.total_tokens,))
        idx1 = reshape(Slice(-1, 1, 2)(position_ids), (self.total_tokens,))
        idx2 = reshape(Slice(-1, 2, 3)(position_ids), (self.total_tokens,))
        idx3 = reshape(Slice(-1, 3, 4)(position_ids), (self.total_tokens,))
        cos_half = concat(
            (
                gather(self.rope_cos_0.value(), idx0, dim=0),
                gather(self.rope_cos_1.value(), idx1, dim=0),
                gather(self.rope_cos_2.value(), idx2, dim=0),
                gather(self.rope_cos_3.value(), idx3, dim=0),
            ),
            dim=-1,
        )
        sin_half = concat(
            (
                gather(self.rope_sin_0.value(), idx0, dim=0),
                gather(self.rope_sin_1.value(), idx1, dim=0),
                gather(self.rope_sin_2.value(), idx2, dim=0),
                gather(self.rope_sin_3.value(), idx3, dim=0),
            ),
            dim=-1,
        )
        cos = reshape(concat((cos_half, cos_half), dim=-1), (1, self.total_tokens, 1, self.head_dim))
        sin = reshape(concat((sin_half, sin_half), dim=-1), (1, self.total_tokens, 1, self.head_dim))
        return cos, sin


class MOSSWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.video_embedder = nn.Linear(config.latent_channels, config.dim, bits=bits, bias=True)

    def forward(self, image_latents: Tensor, text_tokens: Tensor, image_mask: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        img_tokens = self.video_embedder(where(keep, image_latents, full((1, 1, 1), 0.0, dtype="float16")))
        joint = add(mul(img_tokens, image_mask), text_tokens)
        return where(keep, joint, full((1, 1, 1), 1.0, dtype="float16"))


class MOSSWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_heads
        self.head_dim = config.head_dim
        self.norm1 = nn.RMSNorm(config.dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "q.weight": CheckpointBinding("proj.q.weight"),
                "k.weight": CheckpointBinding("proj.k.weight"),
                "v.weight": CheckpointBinding("proj.v.weight"),
            }
        )

    def forward(
        self, hidden: Tensor, cos: Tensor, sin: Tensor, modulation: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        hidden = where(reshape(keep_raw, (1, self.window, 1)), hidden, full((1, 1, 1), 1.0, dtype="float16"))
        shift_a = Slice(1, 0, 1)(modulation)
        scale_a = Slice(1, 1, 2)(modulation)
        y = add(mul(self.norm1(hidden), add(scale_a, 1.0)), shift_a)
        q = self.q_norm(reshape(self.q(y), (1, self.window, self.heads, self.head_dim)))
        k = self.k_norm(reshape(self.k(y), (1, self.window, self.heads, self.head_dim)))
        v = transpose(reshape(self.v(y), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        keep_kv = transpose(keep_raw, (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_kv, k, zero), where(keep_kv, v, zero), kv_precision="hmfp8")
        return q, k, v


class MOSSWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.o = nn.Linear(config.dim, config.dim, bits=attention_bits, bias=False)
        self.norm2 = nn.RMSNorm(config.dim, eps=1e-6)
        self.ffn_up = nn.Linear(config.dim, config.ffn_dim, bits=ffn_bits, bias=False)
        self.ffn_gate = nn.Linear(config.dim, config.ffn_dim, bits=ffn_bits, bias=False)
        self.ffn_down = nn.Linear(config.ffn_dim, config.dim, bits=ffn_bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "o.weight": CheckpointBinding("proj.o.weight"),
                "ffn_up.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight", (TensorTransform.narrow(axis=0, start=0, length=config.ffn_dim),)
                ),
                "ffn_gate.weight": CheckpointBinding(
                    "proj.ffn_up_gate.weight",
                    (TensorTransform.narrow(axis=0, start=config.ffn_dim, length=config.ffn_dim),),
                ),
                "ffn_down.weight": CheckpointBinding("proj.ffn_down.weight"),
            }
        )

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, mask: Tensor) -> Tensor:
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep_raw, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep_raw, (1, self.window, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        gate_a = Slice(1, 2, 3)(modulation)
        shift_f = Slice(1, 3, 4)(modulation)
        scale_f = Slice(1, 4, 5)(modulation)
        gate_f = Slice(1, 5, 6)(modulation)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.dim))
        hidden = add(hidden, mul(self.o(merged), gate_a))
        y = add(mul(self.norm2(hidden), add(scale_f, 1.0)), shift_f)
        ffn_out = self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))
        return where(keep, add(hidden, mul(ffn_out, gate_f)), one)


class MOSSWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.final_norm_video = nn.RMSNorm(config.dim, eps=1e-6)
        self.final_linear_video = nn.Linear(config.dim, config.latent_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, head: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        shift = Slice(1, 0, 1)(head)
        scale = Slice(1, 1, 2)(head)
        out = self.final_linear_video(add(mul(self.final_norm_video(hidden), add(scale, 1.0)), shift))
        return where(keep, out, full((1, 1, 1), 0.0, dtype="float16"))


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    joint_length: int = 8192,
    max_text_length: int = 1024,
    rope_extent: tuple[int, int] = (96, 96),
    skip_layer: int | None = None,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic MOSS Image DiT with active-prefix windowed QKV/FFN."""
    if joint_length <= 0 or joint_length % 64:
        raise ValueError("dynamic MOSS Image transformer requires joint_length to be a positive multiple of 64")
    if skip_layer is not None and not 0 <= skip_layer < config.num_layers:
        raise ValueError(f"skip_layer must be in [0, {config.num_layers})")
    layer_indices = tuple(i for i in range(config.num_layers) if i != skip_layer)
    component_name = "transformer" if skip_layer is None else "transformer_uncond"
    suffix = "" if skip_layer is None else f"_skip{skip_layer}"
    qw = gcd(joint_length, 512)
    pw = gcd(joint_length, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.dim, config.num_heads, config.head_dim

    inputs = {
        "image_latents": tir.TensorSpec((1, joint_length, config.latent_channels)),
        "text_tokens": tir.TensorSpec((1, joint_length, width)),
        "image_mask": tir.TensorSpec((1, joint_length, 1)),
        "position_ids": tir.TensorSpec((joint_length, 4), "int32"),
        "time_features": tir.TensorSpec((1, config.freq_dim)),
        "joint_attention_mask": tir.TensorSpec((1, 1, 1, joint_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"velocity_tokens": tir.TensorSpec((1, joint_length, config.latent_channels))}

    builder = GraphBuilder(bits)
    image_mask_layout = "128W" if pw % 128 == 0 else "64W"
    graph = tir.GraphBuilder(inputs, input_layouts={"image_mask": image_mask_layout})
    (
        image_latents,
        text_tokens,
        image_mask,
        position_ids,
        time_features,
        joint_attention_mask,
        active_tokens,
    ) = graph.inputs

    modulation, head = graph.call(builder.stage(MOSSTimeMod(config, bits)), time_features, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, joint_length, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, joint_length, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, joint_length, 1, dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, joint_length, 1, dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        MOSSRopeStage(
            config,
            total_tokens=joint_length,
            max_text=max_text_length,
            max_h=rope_extent[0],
            max_w=rope_extent[1],
        )
    )
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, joint_length, 1, dim), axis=1, offset=0),
            graph.view(sin_buf, (1, joint_length, 1, dim), axis=1, offset=0),
        ),
    )

    entry_stage = builder.stage(MOSSWindowEntry(config, window=pw, bits=bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                entry_stage,
                graph.view(image_latents, (1, pw, config.latent_channels), axis=1, index=window),
                graph.view(text_tokens, (1, pw, width), axis=1, index=window),
                graph.view(image_mask, (1, pw, 1), axis=1, index=window),
                graph.view(joint_attention_mask, (1, 1, 1, pw), axis=3, index=window),
                outputs=(graph.view(state, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    qkv_shape = (1, heads, joint_length, dim)
    qkv = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, dim, capacity=joint_length)
    attention = replace(
        builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, local_indices: Sequence[int], layer: Any) -> None:
        mapped = tuple(layer_indices[i] for i in local_indices)
        qkv_stage = builder.stage(MOSSWindowQKV(config, qw, attn_bits), prefix="layers", indices=mapped)
        post_stage = builder.stage(
            MOSSWindowPost(config, pw, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="layers",
            indices=mapped,
        )
        with graph.loop(active_tokens, capacity=joint_length // qw, tile=qw) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=window),
                graph.view(cos_buf, (1, qw, 1, dim), axis=1, index=window),
                graph.view(sin_buf, (1, qw, 1, dim), axis=1, index=window),
                modulation,
                graph.view(joint_attention_mask, (1, 1, 1, qw), axis=3, index=window),
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            joint_attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                modulation,
                graph.view(joint_attention_mask, (1, 1, 1, pw), axis=3, index=window),
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, len(layer_indices)), state, residual, emit_layer)

    velocity_buf = graph.buffer(outputs["velocity_tokens"], name="velocity_tokens")
    out_stage = builder.stage(MOSSWindowOutput(config, pw, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=joint_length // pw, tile=pw) as window:
            graph.call(
                out_stage,
                graph.view(hidden, (1, pw, width), axis=1, index=window),
                head,
                graph.view(joint_attention_mask, (1, 1, 1, pw), axis=3, index=window),
                outputs=(graph.view(velocity_buf, (1, pw, config.latent_channels), axis=1, index=window),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_joint_{joint_length}{suffix}",
        component_name,
        graph.build({"velocity_tokens": velocity_buf}),
        inputs,
        outputs,
    )
