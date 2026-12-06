"""Dynamic active-prefix SD3.5 MMDiT transformer with windowed image QKV/FFN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    LayerNorm,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    full,
    mul,
    nn,
    reshape,
    silu,
    transpose,
)
from tiiny_craft import static_attention as craft_static_attention
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.transformer import (
    SD35FeedForward,
    TransformerConfig,
)


class SD35TimeAndTextEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.timestep_fc1 = nn.Linear(config.timestep_projection_dim, d, bits=bits, bias=True)
        self.timestep_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.text_fc1 = nn.Linear(config.pooled_projection_dim, d, bits=bits, bias=True)
        self.text_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "timestep_fc1.weight": CheckpointBinding("time_text_embed.timestep_embedder.linear_1.weight"),
                "timestep_fc1.bias": CheckpointBinding("time_text_embed.timestep_embedder.linear_1.bias"),
                "timestep_fc2.weight": CheckpointBinding("time_text_embed.timestep_embedder.linear_2.weight"),
                "timestep_fc2.bias": CheckpointBinding("time_text_embed.timestep_embedder.linear_2.bias"),
                "text_fc1.weight": CheckpointBinding("time_text_embed.text_embedder.linear_1.weight"),
                "text_fc1.bias": CheckpointBinding("time_text_embed.text_embedder.linear_1.bias"),
                "text_fc2.weight": CheckpointBinding("time_text_embed.text_embedder.linear_2.weight"),
                "text_fc2.bias": CheckpointBinding("time_text_embed.text_embedder.linear_2.bias"),
                "context_embedder.weight": CheckpointBinding("context_embedder.weight"),
                "context_embedder.bias": CheckpointBinding("context_embedder.bias"),
            }
        )

    def forward(
        self, prompt_embeds: Tensor, pooled_prompt_embeds: Tensor, timestep_proj: Tensor
    ) -> tuple[Tensor, Tensor]:
        t_emb = self.timestep_fc2(silu(self.timestep_fc1(timestep_proj)))
        p_emb = self.text_fc2(silu(self.text_fc1(pooled_prompt_embeds)))
        temb = add(t_emb, p_emb)
        context = self.context_embedder(prompt_embeds)
        return context, temb


class SD35ImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.patch_embed = nn.Linear(config.patch_input_dim, d, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    "pos_embed.proj.weight",
                    transforms=(TensorTransform("reshape", (d, config.patch_input_dim)),),
                ),
                "patch_embed.bias": CheckpointBinding("pos_embed.proj.bias"),
            }
        )

    def forward(self, latent_patches: Tensor, position_embedding: Tensor) -> Tensor:
        return add(self.patch_embed(latent_patches), position_embedding)


class SD35JointMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.dim = d
        self.norm1 = nn.Module()
        self.norm1.linear = nn.Linear(d, 6 * d, bits=bits, bias=True)
        self.norm1_context = nn.Module()
        self.norm1_context.linear = nn.Linear(d, 6 * d, bits=bits, bias=True)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        t = silu(temb)
        return reshape(self.norm1.linear(t), (1, 1, 6 * d)), reshape(self.norm1_context.linear(t), (1, 1, 6 * d))


class SD35LastMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.dim = d
        self.norm1 = nn.Module()
        self.norm1.linear = nn.Linear(d, 6 * d, bits=bits, bias=True)
        self.norm1_context = nn.Module()
        self.norm1_context.linear = nn.Linear(d, 2 * d, bits=bits, bias=True)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        t = silu(temb)
        return reshape(self.norm1.linear(t), (1, 1, 6 * d)), reshape(self.norm1_context.linear(t), (1, 1, 2 * d))


class SD35TextQKV(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        text_length: int,
        padded_text_length: int,
        bits: int,
        *,
        context_pre_only: bool = False,
    ) -> None:
        self.text_length = text_length
        self.padded_text_length = padded_text_length
        self.pad = padded_text_length - text_length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.hidden_size
        self.context_pre_only = context_pre_only
        d, hd = self.dim, self.head_dim

        self.attn = nn.Module()
        if not context_pre_only:
            self.attn.add_q_proj = nn.Linear(d, d, bits=bits, bias=True)
            self.attn.norm_added_q = nn.RMSNorm(hd, eps=1e-6)
        self.attn.add_k_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.attn.add_v_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.attn.norm_added_k = nn.RMSNorm(hd, eps=1e-6)

    def _pad_heads(self, tensor: Tensor) -> Tensor:
        if self.pad == 0:
            return tensor
        zeros = full((1, self.heads, self.pad, self.head_dim), 0.0, dtype="float16")
        return concat((tensor, zeros), dim=2)

    def forward(self, context: Tensor, mod_txt: Tensor) -> tuple[Tensor, ...]:
        d, h, hd, t = self.dim, self.heads, self.head_dim, self.text_length
        if self.context_pre_only:
            scale = add(Slice(2, 0, d)(mod_txt), 1.0)
            shift = Slice(2, d, 2 * d)(mod_txt)
        else:
            shift = Slice(2, 0, d)(mod_txt)
            scale = add(Slice(2, d, 2 * d)(mod_txt), 1.0)
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(context), scale), shift)
        k = self.attn.norm_added_k(transpose(reshape(self.attn.add_k_proj(normed), (1, t, h, hd)), (0, 2, 1, 3)))
        v = transpose(reshape(self.attn.add_v_proj(normed), (1, t, h, hd)), (0, 2, 1, 3))
        k, v = self._pad_heads(k), self._pad_heads(v)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        if self.context_pre_only:
            return k, v
        q = self.attn.norm_added_q(transpose(reshape(self.attn.add_q_proj(normed), (1, t, h, hd)), (0, 2, 1, 3)))
        q = mul(self._pad_heads(q), hd**-0.5)
        return q, k, v


class SD35ImageWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.hidden_size
        d, hd = self.dim, self.head_dim
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(d, d, bits=bits, bias=True)
        self.attn.to_k = nn.Linear(d, d, bits=bits, bias=True)
        self.attn.to_v = nn.Linear(d, d, bits=bits, bias=True)
        self.attn.norm_q = nn.RMSNorm(hd, eps=1e-6)
        self.attn.norm_k = nn.RMSNorm(hd, eps=1e-6)

    def forward(self, hidden: Tensor, mod_img: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d, h, hd, w = self.dim, self.heads, self.head_dim, self.window
        shift = Slice(2, 0, d)(mod_img)
        scale = add(Slice(2, d, 2 * d)(mod_img), 1.0)
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale), shift)
        q = self.attn.norm_q(transpose(reshape(self.attn.to_q(normed), (1, w, h, hd)), (0, 2, 1, 3)))
        k = self.attn.norm_k(transpose(reshape(self.attn.to_k(normed), (1, w, h, hd)), (0, 2, 1, 3)))
        v = transpose(reshape(self.attn.to_v(normed), (1, w, h, hd)), (0, 2, 1, 3))
        q = mul(q, hd**-0.5)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class SD35TextPost(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.text_length = text_length
        self.dim = config.hidden_size
        d = self.dim
        self.attn = nn.Module()
        self.attn.to_add_out = nn.Linear(d, d, bits=attention_bits, bias=True)
        self.ff_context = SD35FeedForward(d, ffn_bits)

    def forward(self, context: Tensor, attended_padded: Tensor, mod_txt: Tensor) -> Tensor:
        d = self.dim
        gate_msa = Slice(2, 2 * d, 3 * d)(mod_txt)
        shift_mlp = Slice(2, 3 * d, 4 * d)(mod_txt)
        scale_mlp = add(Slice(2, 4 * d, 5 * d)(mod_txt), 1.0)
        gate_mlp = Slice(2, 5 * d, 6 * d)(mod_txt)
        valid_ctx = Slice(2, 0, self.text_length)(attended_padded)
        attended = reshape(transpose(valid_ctx, (0, 2, 1, 3)), (1, self.text_length, d))
        context = add(context, mul(gate_msa, self.attn.to_add_out(attended)))
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(context), scale_mlp), shift_mlp)
        return add(context, mul(gate_mlp, self.ff_context(normed)))


class SD35ImageWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.hidden_size
        d = self.dim
        self.attn = nn.Module()
        self.attn.to_out = nn.Linear(d, d, bits=attention_bits, bias=True)
        self.attn.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "to_out.bias": CheckpointBinding("to_out.0.bias"),
            }
        )
        self.ff = SD35FeedForward(d, ffn_bits)

    def forward(self, hidden: Tensor, attended_window: Tensor, mod_img: Tensor) -> Tensor:
        d = self.dim
        gate_msa = Slice(2, 2 * d, 3 * d)(mod_img)
        shift_mlp = Slice(2, 3 * d, 4 * d)(mod_img)
        scale_mlp = add(Slice(2, 4 * d, 5 * d)(mod_img), 1.0)
        gate_mlp = Slice(2, 5 * d, 6 * d)(mod_img)
        attended = reshape(transpose(attended_window, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.attn.to_out(attended)))
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale_mlp), shift_mlp)
        return add(hidden, mul(gate_mlp, self.ff(normed)))


class SD35LastAttentionStage(nn.Model):
    """Static attention with distinct active image Q length and joint KV length."""

    def __init__(self, *, tiles: tuple[int, int] = (512, 1024), head_tile: int | None = None) -> None:
        self.tiles = tiles
        self.head_tile = head_tile

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        valid_kv_length: Tensor,
        valid_q_length: Tensor,
    ) -> Tensor:
        return craft_static_attention(
            query,
            key,
            value,
            mask,
            valid_kv_length=valid_kv_length,
            valid_q_length=valid_q_length,
            tiles=self.tiles,
            head_tile=self.head_tile,
            prescaled=True,
        )


class SD35FinalMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.norm_out = nn.Module()
        self.norm_out.linear = nn.Linear(self.dim, 2 * self.dim, bits=bits, bias=True)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        mod = reshape(self.norm_out.linear(silu(temb)), (1, 1, 2 * d))
        return add(Slice(2, 0, d)(mod), 1.0), Slice(2, d, 2 * d)(mod)


class SD35WindowHead(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.proj_out = nn.Linear(config.hidden_size, config.patch_output_dim, bits=bits, bias=True)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        normed = add(mul(LayerNorm(self.dim, eps=1e-6, force_fp32=True)(hidden), scale), shift)
        return self.proj_out(normed)


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    text_sequence_length: int = 333,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic SD3.5 MMDiT with ``[text, image]`` active-prefix packing."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic SD3.5 requires image_token_capacity to be a positive multiple of 64")
    if text_sequence_length <= 0:
        raise ValueError("dynamic SD3.5 requires positive text_sequence_length")
    padded_text_length = ceil_multiple(text_sequence_length, 256)
    total_tokens = padded_text_length + image_token_capacity
    img_window = gcd(image_token_capacity, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim

    inputs = {
        "latent_patches": tir.TensorSpec((1, image_token_capacity, config.patch_input_dim)),
        "prompt_embeds": tir.TensorSpec((1, text_sequence_length, config.joint_attention_dim)),
        "pooled_prompt_embeds": tir.TensorSpec((1, config.pooled_projection_dim)),
        "timestep_proj": tir.TensorSpec((1, config.timestep_projection_dim)),
        "position_embedding": tir.TensorSpec((1, image_token_capacity, width)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"noise_prediction_patches": tir.TensorSpec((1, image_token_capacity, config.patch_output_dim))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        latent_patches,
        prompt_embeds,
        pooled_prompt_embeds,
        timestep_proj,
        position_embedding,
        attention_mask,
        active_tokens,
        active_image,
    ) = graph.inputs

    txt_state = graph.buffer(tir.TensorSpec((1, text_sequence_length, width)), name="txt_workspace")
    txt_residual = graph.buffer(tir.TensorSpec((1, text_sequence_length, width)), name="txt_residual")
    img_state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_workspace")
    img_residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_residual")

    _, temb = graph.call(
        builder.stage(SD35TimeAndTextEntry(config, bits)),
        prompt_embeds,
        pooled_prompt_embeds,
        timestep_proj,
        outputs=(graph.view(txt_state, (1, text_sequence_length, width), axis=1, offset=0), "temb"),
    )

    img_entry = builder.stage(SD35ImageWindowEntry(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_entry,
                graph.view(latent_patches, (1, img_window, config.patch_input_dim), axis=1, index=w_idx),
                graph.view(position_embedding, (1, img_window, width), axis=1, index=w_idx),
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

    def emit_joint_layer(
        src_img: Any, dst_img: Any, src_txt: Any, dst_txt: Any, indices: Sequence[int], layer: Any
    ) -> None:
        mod_stage = builder.stage(SD35JointMod(config, bits), prefix="transformer_blocks", indices=indices)
        txt_qkv = builder.stage(
            SD35TextQKV(config, text_sequence_length, padded_text_length, attn_bits, context_pre_only=False),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_qkv = builder.stage(
            SD35ImageWindowQKV(config, img_window, attn_bits), prefix="transformer_blocks", indices=indices
        )
        txt_post = builder.stage(
            SD35TextPost(config, text_sequence_length, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_post = builder.stage(
            SD35ImageWindowPost(config, img_window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        mod_img, mod_txt = graph.call(mod_stage, temb, outputs=2, layer=layer)
        graph.call(
            txt_qkv,
            graph.view(src_txt, (1, text_sequence_length, width), axis=1, offset=0),
            mod_txt,
            outputs=tuple(
                graph.view(buf, (1, heads, padded_text_length, head_dim), axis=2, offset=0) for buf in qkv
            ),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_qkv,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                mod_img,
                outputs=tuple(
                    graph.view(buf, (1, heads, img_window, head_dim), axis=2, offset=padded_text_length, index=w_idx)
                    for buf in qkv
                ),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        graph.call(
            txt_post,
            graph.view(src_txt, (1, text_sequence_length, width), axis=1, offset=0),
            graph.view(context, (1, heads, padded_text_length, head_dim), axis=2, offset=0),
            mod_txt,
            outputs=(graph.view(dst_txt, (1, text_sequence_length, width), axis=1, offset=0),),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_post,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                graph.view(
                    context, (1, heads, img_window, head_dim), axis=2, offset=padded_text_length, index=w_idx
                ),
                mod_img,
                outputs=(graph.view(dst_img, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    main_layers = config.num_layers - 1
    pairs = main_layers // 2
    if pairs:
        with graph.loop(pairs) as layer:
            emit_joint_layer(img_state, img_residual, txt_state, txt_residual, range(0, pairs * 2, 2), layer)
            emit_joint_layer(img_residual, img_state, txt_residual, txt_state, range(1, pairs * 2, 2), layer)
    cur_img, nxt_img, cur_txt = img_state, img_residual, txt_state
    if main_layers % 2:
        with graph.loop(1) as layer:
            emit_joint_layer(img_state, img_residual, txt_state, txt_residual, (main_layers - 1,), layer)
        cur_img, nxt_img, cur_txt = img_residual, img_state, txt_residual

    # Final block (context_pre_only=True): text contributes K/V only; image Q attends over active [text, image] KV.
    last_idx = (config.num_layers - 1,)
    last_q = graph.buffer(tir.TensorSpec((1, heads, image_token_capacity, head_dim)), name="last_query", native=True)
    last_ctx = graph.buffer(tir.TensorSpec((1, heads, image_token_capacity, head_dim)), name="last_context")
    last_attn = replace(
        builder.stage(SD35LastAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )
    last_mod_stage = builder.stage(SD35LastMod(config, bits), prefix="transformer_blocks", indices=last_idx)
    last_txt_kv = builder.stage(
        SD35TextQKV(config, text_sequence_length, padded_text_length, attn_bits, context_pre_only=True),
        prefix="transformer_blocks",
        indices=last_idx,
    )
    last_img_qkv = builder.stage(
        SD35ImageWindowQKV(config, img_window, attn_bits), prefix="transformer_blocks", indices=last_idx
    )
    last_img_post = builder.stage(
        SD35ImageWindowPost(config, img_window, attention_bits=attn_bits, ffn_bits=mlp_bits),
        prefix="transformer_blocks",
        indices=last_idx,
    )
    with graph.loop(1) as layer:
        last_mod_img, last_mod_txt = graph.call(last_mod_stage, temb, outputs=2, layer=layer)
        graph.call(
            last_txt_kv,
            graph.view(cur_txt, (1, text_sequence_length, width), axis=1, offset=0),
            last_mod_txt,
            outputs=(
                graph.view(qkv[1], (1, heads, padded_text_length, head_dim), axis=2, offset=0),
                graph.view(qkv[2], (1, heads, padded_text_length, head_dim), axis=2, offset=0),
            ),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                last_img_qkv,
                graph.view(cur_img, (1, img_window, width), axis=1, index=w_idx),
                last_mod_img,
                outputs=(
                    graph.view(last_q, (1, heads, img_window, head_dim), axis=2, index=w_idx),
                    graph.view(
                        qkv[1], (1, heads, img_window, head_dim), axis=2, offset=padded_text_length, index=w_idx
                    ),
                    graph.view(
                        qkv[2], (1, heads, img_window, head_dim), axis=2, offset=padded_text_length, index=w_idx
                    ),
                ),
                layer=layer,
            )
        graph.call(
            last_attn,
            last_q,
            qkv[1],
            qkv[2],
            attention_mask,
            active_tokens,
            active_image,
            outputs=(graph.view(last_ctx, (1, heads, image_token_capacity, head_dim)),),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                last_img_post,
                graph.view(cur_img, (1, img_window, width), axis=1, index=w_idx),
                graph.view(last_ctx, (1, heads, img_window, head_dim), axis=2, index=w_idx),
                last_mod_img,
                outputs=(graph.view(nxt_img, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    out_scale, out_shift = graph.call(builder.stage(SD35FinalMod(config, bits)), temb, outputs=2)
    out_buf = graph.buffer(outputs["noise_prediction_patches"], name="noise_prediction_patches")
    head_stage = builder.stage(SD35WindowHead(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                head_stage,
                graph.view(nxt_img, (1, img_window, width), axis=1, index=w_idx),
                out_scale,
                out_shift,
                outputs=(graph.view(out_buf, (1, img_window, config.patch_output_dim), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_dynamic_{image_token_capacity}_text{text_sequence_length}",
        "transformer",
        graph.build({"noise_prediction_patches": out_buf}),
        inputs,
        outputs,
    )
