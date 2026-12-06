"""Dynamic active-prefix Flux.2 DiT (dual-stream + single-stream) with windowed QKV/FFN."""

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
    mul,
    nn,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.common.craft.schedule import CopyHidden, append_ping_pong_layers
from tiiny_export.exporters.image_gen.flux.craft.transformer import (
    AxisRopeTable,
    FluxFeedForward,
    TextRopeConstant,
    TransformerConfig,
)


class FluxTimeAndTextEntry(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.config = config
        self.text_length = text_length
        d = config.inner_dim
        self.time_in = nn.Linear(config.timestep_guidance_channels, d, bits=bits, bias=False)
        self.time_out = nn.Linear(d, d, bits=bits, bias=False)
        self.mod_img = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_txt = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_single = nn.Linear(d, 3 * d, bits=bits, bias=False)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_1.weight"),
                "time_out.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_2.weight"),
                "mod_img.weight": CheckpointBinding("double_stream_modulation_img.linear.weight"),
                "mod_txt.weight": CheckpointBinding("double_stream_modulation_txt.linear.weight"),
                "mod_single.weight": CheckpointBinding("single_stream_modulation.linear.weight"),
            }
        )
        self.text_cos = DerivedConstant(
            f"dit.rope.text.cos.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, False),
        )
        self.text_sin = DerivedConstant(
            f"dit.rope.text.sin.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, True),
        )

    def forward(
        self, prompt_embeds: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        d = self.config.inner_dim
        hd = self.config.attention_head_dim
        temb = self.time_out(silu(self.time_in(timestep)))
        temb_silu = silu(temb)
        mod_img = reshape(self.mod_img(temb_silu), (1, 1, 6 * d))
        mod_txt = reshape(self.mod_txt(temb_silu), (1, 1, 6 * d))
        mod_single = reshape(self.mod_single(temb_silu), (1, 1, 3 * d))
        encoder_hidden = self.context_embedder(prompt_embeds)
        txt_cos = reshape(self.text_cos.value(), (1, self.text_length, 1, hd))
        txt_sin = reshape(self.text_sin.value(), (1, self.text_length, 1, hd))
        return encoder_hidden, temb, mod_img, mod_txt, mod_single, txt_cos, txt_sin


class FluxImageRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        image_tokens: int,
        axis_lengths: tuple[int, int, int, int],
    ) -> None:
        self.config = config
        self.image_tokens = image_tokens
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

    def forward(self, latent_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines, sines = [], []
        for axis, width in enumerate(self.config.axes_dims_rope):
            indices = reshape(Slice(2, axis, axis + 1)(latent_ids), (self.image_tokens,))
            for kind, values in (("cos", cosines), ("sin", sines)):
                table = getattr(self, f"rope_{axis}_{kind}").value()
                values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        hd = self.config.attention_head_dim
        cos = reshape(concat((cos_half, cos_half), -1), (1, self.image_tokens, 1, hd))
        sin = reshape(concat((sin_half, sin_half), -1), (1, self.image_tokens, 1, hd))
        return cos, sin


class FluxImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.x_embedder = nn.Linear(config.in_channels, config.inner_dim, bits=bits, bias=False)

    def forward(self, latent: Tensor) -> Tensor:
        return self.x_embedder(latent)


class FluxDualTextQKV(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.text_length = text_length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.norm1_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = nn.Module()
        self.attn.add_q_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.add_k_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.add_v_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.norm_added_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.attn.norm_added_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        self.attn.set_checkpoint_bindings(
            {
                "add_q_proj.weight": CheckpointBinding("add_q_proj.weight", proj_tf),
                "add_k_proj.weight": CheckpointBinding("add_k_proj.weight", proj_tf),
                "norm_added_q.weight": CheckpointBinding("norm_added_q.weight", norm_tf),
                "norm_added_k.weight": CheckpointBinding("norm_added_k.weight", norm_tf),
            }
        )

    def forward(
        self, encoder_hidden: Tensor, mod_txt: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = Slice(-1, 0, d)(mod_txt)
        scale = Slice(-1, d, 2 * d)(mod_txt)
        normed = add(mul(add(scale, 1.0), self.norm1_context(encoder_hidden)), shift)
        shape = (1, self.text_length, self.heads, self.head_dim)
        q = self.attn.norm_added_q(reshape(self.attn.add_q_proj(normed), shape))
        k = self.attn.norm_added_k(reshape(self.attn.add_k_proj(normed), shape))
        v = transpose(reshape(self.attn.add_v_proj(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class FluxDualImageWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.norm1 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.to_k = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.to_v = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.attn.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        self.attn.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", proj_tf),
                "to_k.weight": CheckpointBinding("to_k.weight", proj_tf),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
            }
        )

    def forward(self, hidden: Tensor, mod_img: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = Slice(-1, 0, d)(mod_img)
        scale = Slice(-1, d, 2 * d)(mod_img)
        normed = add(mul(add(scale, 1.0), self.norm1(hidden)), shift)
        shape = (1, self.window, self.heads, self.head_dim)
        q = self.attn.norm_q(reshape(self.attn.to_q(normed), shape))
        k = self.attn.norm_k(reshape(self.attn.to_k(normed), shape))
        v = transpose(reshape(self.attn.to_v(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class FluxDualTextPost(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.text_length = text_length
        self.dim = config.inner_dim
        self.attn = nn.Module()
        self.attn.to_add_out = nn.Linear(self.dim, self.dim, bits=attention_bits, bias=False)
        self.norm2_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.ff_context = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_bits)

    def forward(self, encoder_hidden: Tensor, context: Tensor, mod_txt: Tensor) -> Tensor:
        d = self.dim
        gate_msa = Slice(-1, 2 * d, 3 * d)(mod_txt)
        shift_mlp = Slice(-1, 3 * d, 4 * d)(mod_txt)
        scale_mlp = Slice(-1, 4 * d, 5 * d)(mod_txt)
        gate_mlp = Slice(-1, 5 * d, 6 * d)(mod_txt)
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.text_length, d))
        encoder_hidden = add(encoder_hidden, mul(gate_msa, self.attn.to_add_out(attended)))
        normed = add(mul(self.norm2_context(encoder_hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(encoder_hidden, mul(gate_mlp, self.ff_context(normed)))


class FluxDualImageWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.inner_dim
        self.attn = nn.Module()
        self.attn.to_out = nn.Linear(self.dim, self.dim, bits=attention_bits, bias=False)
        self.attn.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})
        self.norm2 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.ff = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, mod_img: Tensor) -> Tensor:
        d = self.dim
        gate_msa = Slice(-1, 2 * d, 3 * d)(mod_img)
        shift_mlp = Slice(-1, 3 * d, 4 * d)(mod_img)
        scale_mlp = Slice(-1, 4 * d, 5 * d)(mod_img)
        gate_mlp = Slice(-1, 5 * d, 6 * d)(mod_img)
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.attn.to_out(attended)))
        normed = add(mul(self.norm2(hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(hidden, mul(gate_mlp, self.ff(normed)))


class FluxSingleWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.to_k = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.to_v = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.attn.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.attn.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        d = self.dim
        self.attn.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=0, length=d), *proj_tf)
                ),
                "to_k.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=d, length=d), *proj_tf)
                ),
                "to_v.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=2 * d, length=d),)
                ),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
            }
        )

    def forward(self, hidden: Tensor, mod_single: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = Slice(-1, 0, d)(mod_single)
        scale = Slice(-1, d, 2 * d)(mod_single)
        normed = add(mul(add(scale, 1.0), self.norm(hidden)), shift)
        shape = (1, self.window, self.heads, self.head_dim)
        q = self.attn.norm_q(reshape(self.attn.to_q(normed), shape))
        k = self.attn.norm_k(reshape(self.attn.to_k(normed), shape))
        v = transpose(reshape(self.attn.to_v(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class FluxSingleWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.inner_dim
        self.mlp_dim = config.mlp_hidden_dim
        self.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = nn.Module()
        self.attn.mlp_gate_proj = nn.Linear(self.dim, self.mlp_dim, bits=ffn_bits, bias=False)
        self.attn.mlp_up_proj = nn.Linear(self.dim, self.mlp_dim, bits=ffn_bits, bias=False)
        self.attn.to_out = nn.Linear(self.dim + self.mlp_dim, self.dim, bits=attention_bits, bias=False)
        d, m = self.dim, self.mlp_dim
        self.attn.set_checkpoint_bindings(
            {
                "mlp_gate_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d, length=m),)
                ),
                "mlp_up_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d + m, length=m),)
                ),
            }
        )

    def forward(self, hidden: Tensor, context: Tensor, mod_single: Tensor) -> Tensor:
        d = self.dim
        shift = Slice(-1, 0, d)(mod_single)
        scale = Slice(-1, d, 2 * d)(mod_single)
        gate = Slice(-1, 2 * d, 3 * d)(mod_single)
        normed = add(mul(add(scale, 1.0), self.norm(hidden)), shift)
        mlp_hidden = mul(silu(self.attn.mlp_gate_proj(normed)), self.attn.mlp_up_proj(normed))
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        return add(hidden, mul(gate, self.attn.to_out(concat((attended, mlp_hidden), -1))))


class FluxFinalMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.inner_dim
        self.norm_out = nn.Module()
        self.norm_out.linear = nn.Linear(self.dim, 2 * self.dim, bits=bits, bias=False)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        emb = self.norm_out.linear(silu(temb))
        return reshape(Slice(-1, 0, d)(emb), (1, 1, d)), reshape(Slice(-1, d, 2 * d)(emb), (1, 1, d))


class FluxWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm_out = nn.Module()
        self.norm_out.norm = nn.LayerNorm(config.inner_dim, eps=config.eps, elementwise_affine=False)
        self.proj_out = nn.Linear(config.inner_dim, config.out_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        return self.proj_out(add(mul(self.norm_out.norm(hidden), add(scale, 1.0)), shift))


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 11776,
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic Flux.2 DiT with windowed dual-stream and single-stream layers."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Flux.2 requires image_token_capacity to be a positive multiple of 64")
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Flux.2 requires context_length to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity
    img_window = gcd(image_token_capacity, 512)
    qw = gcd(total_tokens, 512)
    pw = gcd(total_tokens, 512)
    axis_lengths = (11, max(1, int(rope_extent[0])), max(1, int(rope_extent[1])), context_length)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.inner_dim, config.num_attention_heads, config.attention_head_dim

    inputs = {
        "latent": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "prompt_embeds": tir.TensorSpec((1, context_length, config.joint_attention_dim)),
        "timestep": tir.TensorSpec((1, config.timestep_guidance_channels)),
        "latent_ids": tir.TensorSpec((1, image_token_capacity, 4), "int32"),
        "additive_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"predict": tir.TensorSpec((1, image_token_capacity, config.out_channels))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    latent, prompt_embeds, timestep, latent_ids, additive_mask, active_tokens, active_image = graph.inputs

    txt_state = graph.buffer(tir.TensorSpec((1, context_length, width)), name="txt_workspace")
    txt_residual = graph.buffer(tir.TensorSpec((1, context_length, width)), name="txt_residual")
    img_state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_workspace")
    img_residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_residual")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")

    entry_txt = builder.stage(FluxTimeAndTextEntry(config, context_length, bits))
    _, temb, mod_img, mod_txt, mod_single, _, _ = graph.call(
        entry_txt,
        prompt_embeds,
        timestep,
        outputs=(
            graph.view(txt_state, (1, context_length, width), axis=1, offset=0),
            "temb",
            "mod_img",
            "mod_txt",
            "mod_single",
            graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
        ),
    )

    img_rope = builder.stage(FluxImageRopeStage(config, image_token_capacity, axis_lengths))
    graph.call(
        img_rope,
        latent_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
        ),
    )

    entry_img = builder.stage(FluxImageWindowEntry(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                entry_img,
                graph.view(latent, (1, img_window, config.in_channels), axis=1, index=w_idx),
                outputs=(graph.view(img_state, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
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

    def emit_dual_layer(
        src_img: Any, dst_img: Any, src_txt: Any, dst_txt: Any, indices: Sequence[int], layer: Any
    ) -> None:
        txt_qkv = builder.stage(
            FluxDualTextQKV(config, context_length, attn_bits), prefix="transformer_blocks", indices=indices
        )
        img_qkv = builder.stage(
            FluxDualImageWindowQKV(config, img_window, attn_bits), prefix="transformer_blocks", indices=indices
        )
        txt_post = builder.stage(
            FluxDualTextPost(config, context_length, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_post = builder.stage(
            FluxDualImageWindowPost(config, img_window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        graph.call(
            txt_qkv,
            graph.view(src_txt, (1, context_length, width), axis=1, offset=0),
            mod_txt,
            graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            outputs=tuple(graph.view(buf, (1, heads, context_length, head_dim), axis=2, offset=0) for buf in qkv),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_qkv,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                mod_img,
                graph.view(cos_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                graph.view(sin_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                outputs=tuple(
                    graph.view(buf, (1, heads, img_window, head_dim), axis=2, offset=context_length, index=w_idx)
                    for buf in qkv
                ),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            additive_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        graph.call(
            txt_post,
            graph.view(src_txt, (1, context_length, width), axis=1, offset=0),
            graph.view(context, (1, heads, context_length, head_dim), axis=2, offset=0),
            mod_txt,
            outputs=(graph.view(dst_txt, (1, context_length, width), axis=1, offset=0),),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_post,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, img_window, head_dim), axis=2, offset=context_length, index=w_idx),
                mod_img,
                outputs=(graph.view(dst_img, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    dual_pairs = config.num_layers // 2
    if dual_pairs:
        with graph.loop(dual_pairs) as layer:
            emit_dual_layer(img_state, img_residual, txt_state, txt_residual, range(0, dual_pairs * 2, 2), layer)
            emit_dual_layer(img_residual, img_state, txt_residual, txt_state, range(1, dual_pairs * 2, 2), layer)
    dual_img, dual_txt = img_state, txt_state
    if config.num_layers % 2:
        with graph.loop(1) as layer:
            emit_dual_layer(img_state, img_residual, txt_state, txt_residual, (config.num_layers - 1,), layer)
        dual_img, dual_txt = img_residual, txt_residual

    # Join [text, image] into ping-pong single-stream workspaces.
    joint_state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="joint_workspace")
    joint_residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="joint_residual")
    copy_stage = builder.stage(CopyHidden())
    graph.call(
        copy_stage,
        graph.view(dual_txt, (1, context_length, width), axis=1, offset=0),
        outputs=(graph.view(joint_state, (1, context_length, width), axis=1, offset=0),),
    )
    with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(dual_img, (1, img_window, width), axis=1, index=w_idx),
            outputs=(graph.view(joint_state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
        )

    def emit_single_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        qkv_stage = builder.stage(
            FluxSingleWindowQKV(config, qw, attn_bits), prefix="single_transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            FluxSingleWindowPost(config, pw, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="single_transformer_blocks",
            indices=indices,
        )
        with graph.loop(active_tokens, capacity=total_tokens // qw, tile=qw) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=w_idx),
                mod_single,
                graph.view(cos_buf, (1, qw, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, qw, 1, head_dim), axis=1, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, qw, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            additive_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=total_tokens // pw, tile=pw) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, pw, head_dim), axis=2, index=w_idx),
                mod_single,
                outputs=(graph.view(target, (1, pw, width), axis=1, index=w_idx),),
                layer=layer,
            )

    joint_hidden = append_ping_pong_layers(
        graph, (0, config.num_single_layers), joint_state, joint_residual, emit_single_layer
    )

    out_scale, out_shift = graph.call(builder.stage(FluxFinalMod(config, bits)), temb, outputs=2)
    predict_buf = graph.buffer(outputs["predict"], name="predict")
    out_stage = builder.stage(FluxWindowOutput(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(joint_hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                out_shift,
                outputs=(graph.view(predict_buf, (1, img_window, config.out_channels), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_dynamic_{image_token_capacity}",
        "transformer",
        graph.build({"predict": predict_buf}),
        inputs,
        outputs,
    )
