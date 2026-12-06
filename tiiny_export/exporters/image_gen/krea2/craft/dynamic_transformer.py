"""Dynamic active-prefix Krea 2 DiT with windowed QKV/FFN, GQA expansion, and gated attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    Gather,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    full,
    gelu,
    greater,
    mul,
    nn,
    repeat_interleave,
    reshape,
    sigmoid,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import (
    FP16_MASK_FLOOR,
    ComponentGraph,
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.common.craft.schedule import CopyHidden, append_ping_pong_layers
from tiiny_export.exporters.image_gen.krea2.craft.transformer import (
    AxisRopeTable,
    Krea2RMSNorm,
    Krea2SwiGLU,
    LayerwiseTextBlock,
    RefinerTextBlock,
    TextLayerProjector,
    TransformerConfig,
)


class Krea2TimeAndTextPrep(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.config = config
        self.text_length = text_length
        d = config.hidden_size
        self.time_embed = nn.Module()
        self.time_embed.linear_1 = nn.Linear(config.timestep_embed_dim, d, bits=bits, bias=True)
        self.time_embed.linear_2 = nn.Linear(d, d, bits=bits, bias=True)
        self.time_mod_proj = nn.Linear(d, 6 * d, bits=bits, bias=True)

    def forward(
        self, encoder_hidden_states: Tensor, timestep_embedding: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        temb = self.time_embed.linear_2(gelu(self.time_embed.linear_1(timestep_embedding), approximate=True))
        temb_mod = self.time_mod_proj(gelu(temb, approximate=True))
        text_flat = reshape(
            encoder_hidden_states, (self.text_length, self.config.num_text_layers, self.config.text_hidden_dim)
        )
        return text_flat, temb, temb_mod


class Krea2TextProject(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.text_length = text_length
        self.txt_in = nn.Module()
        self.txt_in.norm = Krea2RMSNorm(config.text_hidden_dim, config.norm_eps)
        self.txt_in.linear_1 = nn.Linear(config.text_hidden_dim, config.hidden_size, bits=bits, bias=True)
        self.txt_in.linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)

    def forward(self, text: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.text_length, 1))
        proj = self.txt_in.linear_2(gelu(self.txt_in.linear_1(self.txt_in.norm(text)), approximate=True))
        return where(keep, proj, full((1, 1, 1), 1.0, dtype="float16"))


class Krea2ImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.img_in = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=True)

    def forward(self, hidden_states: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        img = self.img_in(where(keep, hidden_states, full((1, 1, 1), 0.0, dtype="float16")))
        return where(keep, img, full((1, 1, 1), 1.0, dtype="float16"))


class Krea2RopeWindow(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, axis_lengths: tuple[int, int, int]) -> None:
        self.config = config
        self.window = window
        for axis, width in enumerate(config.axes_dims_rope):
            for kind, sine in (("cos", False), ("sin", True)):
                setattr(
                    self,
                    f"rope_{axis}_{kind}",
                    DerivedConstant(
                        f"dit.rope.axis{axis}.{kind}",
                        (axis_lengths[axis], width),
                        "float16",
                        AxisRopeTable(axis_lengths[axis], width, config.rope_theta, sine),
                    ),
                )

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines, sines = [], []
        for axis, width in enumerate(self.config.axes_dims_rope):
            indices = reshape(Slice(1, axis, axis + 1)(position_ids), (self.window,))
            for kind, values in (("cos", cosines), ("sin", sines)):
                table = getattr(self, f"rope_{axis}_{kind}").value()
                values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        head_dim = self.config.attention_head_dim
        return (
            reshape(concat((cos_half, cos_half), -1), (1, self.window, 1, head_dim)),
            reshape(concat((sin_half, sin_half), -1), (1, self.window, 1, head_dim)),
        )


class Krea2LayerMod(nn.Model):
    def __init__(self, config: TransformerConfig) -> None:
        d = config.hidden_size
        self.scale_shift_table = nn.Parameter((1, 1, 6 * d))
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 1, 6 * d)),)
                )
            }
        )

    def forward(self, temb_mod: Tensor) -> Tensor:
        return add(temb_mod, self.scale_shift_table.value())


class Krea2WindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        d = config.hidden_size
        self.dim = d
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.attention_head_dim
        self.norm1 = Krea2RMSNorm(d, config.norm_eps)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(d, self.heads * self.head_dim, bits=bits, bias=False)
        self.attn.to_k = nn.Linear(d, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.attn.to_v = nn.Linear(d, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.attn.norm_q = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        self.attn.norm_k = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        q_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, d)
        k_tf = interleaved_to_half_rotate_proj(self.kv_heads, self.head_dim, d)
        n_tf = (TensorTransform.add(1), *interleaved_to_half_rotate_norm(self.head_dim))
        self.set_checkpoint_bindings(
            {
                "attn.to_q.weight": CheckpointBinding("attn.to_q.weight", q_tf),
                "attn.to_k.weight": CheckpointBinding("attn.to_k.weight", k_tf),
                "attn.norm_q.weight": CheckpointBinding("attn.norm_q.weight", n_tf),
                "attn.norm_k.weight": CheckpointBinding("attn.norm_k.weight", n_tf),
            }
        )

    def forward(
        self, hidden: Tensor, mod: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        hidden = where(reshape(keep_raw, (1, self.window, 1)), hidden, full((1, 1, 1), 1.0, dtype="float16"))
        prescale = Slice(-1, 0, d)(mod)
        preshift = Slice(-1, d, 2 * d)(mod)
        x = add(mul(add(prescale, 1.0), self.norm1(hidden)), preshift)
        attn = self.attn
        q = attn.norm_q(reshape(attn.to_q(x), (1, self.window, self.heads, self.head_dim)))
        k = attn.norm_k(reshape(attn.to_k(x), (1, self.window, self.kv_heads, self.head_dim)))
        v = transpose(reshape(attn.to_v(x), (1, self.window, self.kv_heads, self.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cosine, sine), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cosine, sine), (0, 2, 1, 3))
        if self.groups > 1:
            k = repeat_interleave(k, self.groups, dim=1)
            v = repeat_interleave(v, self.groups, dim=1)
        keep_kv = transpose(keep_raw, (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_kv, k, zero), where(keep_kv, v, zero), kv_precision="hmfp8")
        return q, k, v


class Krea2WindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        d = config.hidden_size
        self.dim = d
        self.window = window
        self.norm1 = Krea2RMSNorm(d, config.norm_eps)
        self.norm2 = Krea2RMSNorm(d, config.norm_eps)
        self.attn = nn.Module()
        self.attn.to_gate = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.attn.to_out = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.ff = Krea2SwiGLU(d, config.intermediate_size, ffn_bits)
        self.set_checkpoint_bindings({"attn.to_out.weight": CheckpointBinding("attn.to_out.0.weight")})

    def forward(self, hidden: Tensor, context: Tensor, mod: Tensor, mask: Tensor) -> Tensor:
        d = self.dim
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep_raw, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep_raw, (1, self.window, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)

        prescale = Slice(-1, 0, d)(mod)
        preshift = Slice(-1, d, 2 * d)(mod)
        pregate = Slice(-1, 2 * d, 3 * d)(mod)
        postscale = Slice(-1, 3 * d, 4 * d)(mod)
        postshift = Slice(-1, 4 * d, 5 * d)(mod)
        postgate = Slice(-1, 5 * d, 6 * d)(mod)

        x_attn = add(mul(add(prescale, 1.0), self.norm1(hidden)), preshift)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        gated = mul(merged, sigmoid(self.attn.to_gate(x_attn)))
        hidden = add(hidden, mul(pregate, self.attn.to_out(gated)))
        x_ff = add(mul(add(postscale, 1.0), self.norm2(hidden)), postshift)
        result = add(hidden, mul(postgate, self.ff(x_ff)))
        return where(keep, result, one)


class Krea2FinalMod(nn.Model):
    def __init__(self, config: TransformerConfig) -> None:
        d = config.hidden_size
        self.scale_shift_table = nn.Parameter((1, 2, d))
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 2, d)),)
                )
            }
        )

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        mod = add(temb, self.scale_shift_table.value())
        return Slice(1, 0, 1)(mod), Slice(1, 1, 2)(mod)


class Krea2WindowFinal(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        d = config.hidden_size
        self.norm = Krea2RMSNorm(d, config.norm_eps)
        self.linear = nn.Linear(d, config.in_channels, bits=bits, bias=True)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        out = self.linear(add(mul(add(scale, 1.0), self.norm(hidden)), shift))
        return where(keep, out, full((1, 1, 1), 0.0, dtype="float16"))


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic Krea 2 DiT with ``[text, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Krea 2 requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Krea 2 requires image_token_capacity to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity
    window = gcd(total_tokens, 512)
    img_window = gcd(image_token_capacity, 512)
    axis_lengths = (1, rope_extent[0], rope_extent[1])
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim

    inputs = {
        "hidden_states": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.num_text_layers, config.text_hidden_dim)),
        "timestep_embedding": tir.TensorSpec((1, 1, config.timestep_embed_dim)),
        "position_ids": tir.TensorSpec((total_tokens, 3), "int32"),
        "encoder_attention_mask": tir.TensorSpec((1, 1, 1, context_length)),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"sample": tir.TensorSpec((1, image_token_capacity, config.in_channels))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        hidden_states,
        encoder_hidden_states,
        timestep_embedding,
        position_ids,
        encoder_attention_mask,
        image_attention_mask,
        active_tokens,
        active_image,
    ) = graph.inputs

    text_flat, temb, temb_mod = graph.call(
        builder.stage(Krea2TimeAndTextPrep(config, context_length, bits)),
        encoder_hidden_states,
        timestep_embedding,
        outputs=3,
    )

    layerwise = builder.stage(
        LayerwiseTextBlock(config, context_length, bits),
        "text_fusion.layerwise_blocks",
        indices=range(config.num_layerwise_text_blocks),
    )
    project = builder.stage(TextLayerProjector(config, context_length), "text_fusion")
    refiner = builder.stage(
        RefinerTextBlock(config, context_length, bits),
        "text_fusion.refiner_blocks",
        indices=range(config.num_refiner_text_blocks),
    )
    with graph.loop(config.num_layerwise_text_blocks) as layer:
        text_flat = graph.call(layerwise, text_flat, outputs=(text_flat,), layer=layer)
    text = graph.call(project, text_flat, outputs=1)
    with graph.loop(config.num_refiner_text_blocks) as layer:
        text = graph.call(refiner, text, encoder_attention_mask, outputs=(text,), layer=layer)

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, total_tokens)), name="full_mask_workspace")

    graph.call(
        builder.stage(Krea2TextProject(config, context_length, bits)),
        text,
        encoder_attention_mask,
        outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),),
    )
    copy_stage = builder.stage(CopyHidden())
    graph.call(
        copy_stage,
        encoder_attention_mask,
        outputs=(graph.view(mask_buf, (1, 1, 1, context_length), axis=3, offset=0),),
    )
    with graph.loop(image_token_capacity // img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(image_attention_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
            outputs=(graph.view(mask_buf, (1, 1, 1, img_window), axis=3, offset=context_length, index=w_idx),),
        )

    img_entry = builder.stage(Krea2ImageWindowEntry(config, img_window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_entry,
                graph.view(hidden_states, (1, img_window, config.in_channels), axis=1, index=w_idx),
                graph.view(image_attention_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
                layer=layer,
            )

    rope_stage = builder.stage(Krea2RopeWindow(config, total_tokens, axis_lengths))
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, total_tokens, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, total_tokens, 1, head_dim), axis=1, offset=0),
        ),
    )

    qkv_shape = (1, heads, total_tokens, head_dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=total_tokens)
    attention = replace(
        builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        mod_stage = builder.stage(Krea2LayerMod(config), prefix="transformer_blocks", indices=indices)
        qkv_stage = builder.stage(
            Krea2WindowQKV(config, window, attn_bits), prefix="transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            Krea2WindowPost(config, window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        mod = graph.call(mod_stage, temb_mod, outputs=1, layer=layer)
        with graph.loop(active_tokens, capacity=total_tokens // window, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                mod,
                graph.view(cos_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(mask_buf, (1, 1, 1, window), axis=3, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, window, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            mask_buf,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=total_tokens // window, tile=window) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, window, head_dim), axis=2, index=w_idx),
                mod,
                graph.view(mask_buf, (1, 1, 1, window), axis=3, index=w_idx),
                outputs=(graph.view(target, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_scale, out_shift = graph.call(builder.stage(Krea2FinalMod(config), "final_layer"), temb, outputs=2)
    sample_buf = graph.buffer(outputs["sample"], name="sample")
    out_stage = builder.stage(Krea2WindowFinal(config, img_window, bits), "final_layer")
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                out_shift,
                graph.view(image_attention_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=(graph.view(sample_buf, (1, img_window, config.in_channels), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        "transformer",
        graph.build({"sample": sample_buf}),
        inputs,
        outputs,
    )
