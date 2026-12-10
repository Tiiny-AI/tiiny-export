"""SD3.5 MMDiT transformer config, windowed blocks, and graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Tensor,
    TensorTransform,
    add,
    concat,
    full,
    gelu,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_craft import static_attention as craft_static_attention
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class TransformerConfig:
    in_channels: int = 16
    out_channels: int = 16
    patch_size: int = 2
    num_layers: int = 38
    num_attention_heads: int = 38
    attention_head_dim: int = 64
    joint_attention_dim: int = 4096
    caption_projection_dim: int = 2432
    pooled_projection_dim: int = 2048
    timestep_projection_dim: int = 256
    pos_embed_max_size: int = 192
    qk_norm: str = "rms_norm"
    dual_attention_layers: tuple[int, ...] = ()

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def patch_output_dim(self) -> int:
        return self.out_channels * self.patch_size * self.patch_size

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "dual_attention_layers" in values and values["dual_attention_layers"] is not None:
            values["dual_attention_layers"] = tuple(int(v) for v in values["dual_attention_layers"])
        elif "dual_attention_layers" in values:
            values["dual_attention_layers"] = ()
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.num_layers, self.num_attention_heads, self.attention_head_dim) <= 0:
            raise ValueError("SD3.5 transformer dimensions must be positive")
        if self.dual_attention_layers:
            raise ValueError("SD3.5 dual-attention layers are not supported by this Craft graph")
        if self.hidden_size != self.caption_projection_dim:
            raise ValueError("SD3.5 hidden_size must equal caption_projection_dim")
        if self.attention_head_dim % 64 or self.hidden_size % 64:
            raise ValueError("SD3.5 requires 64-aligned head_dim and hidden_size")
        if self.qk_norm != "rms_norm":
            raise ValueError(f"unsupported SD3.5 qk_norm: {self.qk_norm!r}")


class SD35FeedForward(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.proj = nn.Linear(dim, 4 * dim, bits=bits, bias=True)
        self.out = nn.Linear(4 * dim, dim, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding("net.0.proj.weight"),
                "proj.bias": CheckpointBinding("net.0.proj.bias"),
                "out.weight": CheckpointBinding("net.2.weight"),
                "out.bias": CheckpointBinding("net.2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.out(gelu(self.proj(hidden), approximate=True))


class SD35TimeAndTextEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.timestep_fc1 = nn.Linear(config.timestep_projection_dim, d, bits=bits, bias=True)
        self.timestep_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.text_fc1 = nn.Linear(config.pooled_projection_dim, d, bits=bits, bias=True)
        self.text_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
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
        self._configure_bindings(d, config.patch_input_dim)

    def _configure_bindings(self, hidden_size: int, patch_input_dim: int) -> None:
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    "pos_embed.proj.weight",
                    transforms=(TensorTransform("reshape", (hidden_size, patch_input_dim)),),
                ),
                "patch_embed.bias": CheckpointBinding("pos_embed.proj.bias"),
            }
        )

    def forward(self, latent_patches: Tensor, position_embedding: Tensor) -> Tensor:
        return add(self.patch_embed(latent_patches), position_embedding)


class SD35AdaLNLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bits: int) -> None:
        self.out_dim = out_dim
        self.linear = nn.Linear(in_dim, out_dim, bits=bits, bias=True)

    def forward(self, temb_activated: Tensor) -> Tensor:
        return reshape(self.linear(temb_activated), (1, 1, self.out_dim))


class SD35JointMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.norm1 = SD35AdaLNLinear(d, 6 * d, bits)
        self.norm1_context = SD35AdaLNLinear(d, 6 * d, bits)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        t = silu(temb)
        return self.norm1(t), self.norm1_context(t)


class SD35LastMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.norm1 = SD35AdaLNLinear(d, 6 * d, bits)
        self.norm1_context = SD35AdaLNLinear(d, 2 * d, bits)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        t = silu(temb)
        return self.norm1(t), self.norm1_context(t)


class SD35TextQKVAttention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        text_length: int,
        padded_text_length: int,
        bits: int,
        *,
        context_pre_only: bool,
    ) -> None:
        self.text_length = text_length
        self.pad = padded_text_length - text_length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.context_pre_only = context_pre_only
        d, hd = config.hidden_size, self.head_dim
        if not context_pre_only:
            self.add_q_proj = nn.Linear(d, d, bits=bits, bias=True)
            self.norm_added_q = nn.RMSNorm(hd, eps=1e-6)
        self.add_k_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.add_v_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.norm_added_k = nn.RMSNorm(hd, eps=1e-6)

    def _pad_heads(self, tensor: Tensor) -> Tensor:
        if self.pad == 0:
            return tensor
        zeros = full((1, self.heads, self.pad, self.head_dim), 0.0, dtype="float16")
        return concat((tensor, zeros), dim=2)

    def forward(self, normed: Tensor) -> tuple[Tensor, ...]:
        t, h, hd = self.text_length, self.heads, self.head_dim
        k = self.norm_added_k(transpose(reshape(self.add_k_proj(normed), (1, t, h, hd)), (0, 2, 1, 3)))
        v = transpose(reshape(self.add_v_proj(normed), (1, t, h, hd)), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(self._pad_heads(k), self._pad_heads(v), kv_precision="hmfp8")
        if self.context_pre_only:
            return k, v
        q = self.norm_added_q(transpose(reshape(self.add_q_proj(normed), (1, t, h, hd)), (0, 2, 1, 3)))
        q = mul(self._pad_heads(q), hd**-0.5)
        return q, k, v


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
        self.dim = config.hidden_size
        self.context_pre_only = context_pre_only
        self.norm1_context = nn.LayerNorm(self.dim, eps=1e-6, elementwise_affine=False, force_fp32=True)
        self.attn = SD35TextQKVAttention(
            config,
            text_length,
            padded_text_length,
            bits,
            context_pre_only=context_pre_only,
        )

    def forward(self, context: Tensor, mod_txt: Tensor) -> tuple[Tensor, ...]:
        d = self.dim
        if self.context_pre_only:
            scale = add(slice_tensor(mod_txt, 2, 0, d), 1.0)
            shift = slice_tensor(mod_txt, 2, d, 2 * d)
        else:
            shift = slice_tensor(mod_txt, 2, 0, d)
            scale = add(slice_tensor(mod_txt, 2, d, 2 * d), 1.0)
        normed = add(mul(self.norm1_context(context), scale), shift)
        return self.attn(normed)


class SD35ImageQKVAttention(nn.Module):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d, hd = config.hidden_size, self.head_dim
        self.to_q = nn.Linear(d, d, bits=bits, bias=True)
        self.to_k = nn.Linear(d, d, bits=bits, bias=True)
        self.to_v = nn.Linear(d, d, bits=bits, bias=True)
        self.norm_q = nn.RMSNorm(hd, eps=1e-6)
        self.norm_k = nn.RMSNorm(hd, eps=1e-6)

    def forward(self, normed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        w, h, hd = self.window, self.heads, self.head_dim
        q = self.norm_q(transpose(reshape(self.to_q(normed), (1, w, h, hd)), (0, 2, 1, 3)))
        k = self.norm_k(transpose(reshape(self.to_k(normed), (1, w, h, hd)), (0, 2, 1, 3)))
        v = transpose(reshape(self.to_v(normed), (1, w, h, hd)), (0, 2, 1, 3))
        q = mul(q, hd**-0.5)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class SD35ImageWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.dim = config.hidden_size
        self.norm1 = nn.LayerNorm(self.dim, eps=1e-6, elementwise_affine=False, force_fp32=True)
        self.attn = SD35ImageQKVAttention(config, window, bits)

    def forward(self, hidden: Tensor, mod_img: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = slice_tensor(mod_img, 2, 0, d)
        scale = add(slice_tensor(mod_img, 2, d, 2 * d), 1.0)
        normed = add(mul(self.norm1(hidden), scale), shift)
        return self.attn(normed)


class SD35TextOutAttention(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_add_out = nn.Linear(dim, dim, bits=bits, bias=True)

    def forward(self, attended: Tensor) -> Tensor:
        return self.to_add_out(attended)


class SD35TextPost(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.text_length = text_length
        self.dim = config.hidden_size
        d = self.dim
        self.attn = SD35TextOutAttention(d, attention_bits)
        self.norm2_context = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False, force_fp32=True)
        self.ff_context = SD35FeedForward(d, ffn_bits)

    def forward(self, context: Tensor, attended_padded: Tensor, mod_txt: Tensor) -> Tensor:
        d = self.dim
        gate_msa = slice_tensor(mod_txt, 2, 2 * d, 3 * d)
        shift_mlp = slice_tensor(mod_txt, 2, 3 * d, 4 * d)
        scale_mlp = add(slice_tensor(mod_txt, 2, 4 * d, 5 * d), 1.0)
        gate_mlp = slice_tensor(mod_txt, 2, 5 * d, 6 * d)
        valid_ctx = slice_tensor(attended_padded, 2, 0, self.text_length)
        attended = reshape(transpose(valid_ctx, (0, 2, 1, 3)), (1, self.text_length, d))
        context = add(context, mul(gate_msa, self.attn(attended)))
        normed = add(mul(self.norm2_context(context), scale_mlp), shift_mlp)
        return add(context, mul(gate_mlp, self.ff_context(normed)))


class SD35ImageOutAttention(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_out = nn.Linear(dim, dim, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "to_out.bias": CheckpointBinding("to_out.0.bias"),
            }
        )

    def forward(self, attended: Tensor) -> Tensor:
        return self.to_out(attended)


class SD35ImageWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.hidden_size
        d = self.dim
        self.attn = SD35ImageOutAttention(d, attention_bits)
        self.norm2 = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False, force_fp32=True)
        self.ff = SD35FeedForward(d, ffn_bits)

    def forward(self, hidden: Tensor, attended_window: Tensor, mod_img: Tensor) -> Tensor:
        d = self.dim
        gate_msa = slice_tensor(mod_img, 2, 2 * d, 3 * d)
        shift_mlp = slice_tensor(mod_img, 2, 3 * d, 4 * d)
        scale_mlp = add(slice_tensor(mod_img, 2, 4 * d, 5 * d), 1.0)
        gate_mlp = slice_tensor(mod_img, 2, 5 * d, 6 * d)
        attended = reshape(transpose(attended_window, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.attn(attended)))
        normed = add(mul(self.norm2(hidden), scale_mlp), shift_mlp)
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
        self.norm_out = SD35AdaLNLinear(self.dim, 2 * self.dim, bits)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        mod = self.norm_out(silu(temb))
        scale = add(slice_tensor(mod, 2, 0, self.dim), 1.0)
        shift = slice_tensor(mod, 2, self.dim, 2 * self.dim)
        return scale, shift


class SD35WindowHead(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.norm_out = nn.LayerNorm(self.dim, eps=1e-6, elementwise_affine=False, force_fp32=True)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_output_dim, bits=bits, bias=True)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        normed = add(mul(self.norm_out(hidden), scale), shift)
        return self.proj_out(normed)


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    latent_patches: tir.TensorHandle,
    prompt_embeds: tir.TensorHandle,
    pooled_prompt_embeds: tir.TensorHandle,
    timestep_proj: tir.TensorHandle,
    position_embedding: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    out_spec: tir.TensorSpec,
    image_token_capacity: int,
    text_sequence_length: int,
    padded_text_length: int,
    img_window: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
) -> tir.TensorHandle:
    """Wire the dynamic SD3.5 MMDiT schedule with ``[text, image]`` active-prefix packing."""
    total_tokens = padded_text_length + image_token_capacity
    width, heads, head_dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim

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
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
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
    attention = builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)

    def emit_joint_layer(
        src_img: Any,
        dst_img: Any,
        src_txt: Any,
        dst_txt: Any,
        indices: Sequence[int],
        layer: Any,
    ) -> None:
        mod_stage = builder.stage(SD35JointMod(config, bits), prefix="transformer_blocks", indices=indices)
        txt_qkv = builder.stage(
            SD35TextQKV(config, text_sequence_length, padded_text_length, attention_bits, context_pre_only=False),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_qkv = builder.stage(
            SD35ImageWindowQKV(config, img_window, attention_bits), prefix="transformer_blocks", indices=indices
        )
        txt_post = builder.stage(
            SD35TextPost(config, text_sequence_length, attention_bits=attention_bits, ffn_bits=ffn_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_post = builder.stage(
            SD35ImageWindowPost(config, img_window, attention_bits=attention_bits, ffn_bits=ffn_bits),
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
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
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
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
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
    last_attn = builder.stage(SD35LastAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)
    last_mod_stage = builder.stage(SD35LastMod(config, bits), prefix="transformer_blocks", indices=last_idx)
    last_txt_kv = builder.stage(
        SD35TextQKV(config, text_sequence_length, padded_text_length, attention_bits, context_pre_only=True),
        prefix="transformer_blocks",
        indices=last_idx,
    )
    last_img_qkv = builder.stage(
        SD35ImageWindowQKV(config, img_window, attention_bits), prefix="transformer_blocks", indices=last_idx
    )
    last_img_post = builder.stage(
        SD35ImageWindowPost(config, img_window, attention_bits=attention_bits, ffn_bits=ffn_bits),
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
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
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
            active_image_tokens,
            outputs=(graph.view(last_ctx, (1, heads, image_token_capacity, head_dim)),),
            layer=layer,
        )
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                last_img_post,
                graph.view(cur_img, (1, img_window, width), axis=1, index=w_idx),
                graph.view(last_ctx, (1, heads, img_window, head_dim), axis=2, index=w_idx),
                last_mod_img,
                outputs=(graph.view(nxt_img, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    out_scale, out_shift = graph.call(builder.stage(SD35FinalMod(config, bits)), temb, outputs=2)
    out_buf = graph.buffer(out_spec, name="noise_prediction_patches")
    head_stage = builder.stage(SD35WindowHead(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                head_stage,
                graph.view(nxt_img, (1, img_window, width), axis=1, index=w_idx),
                out_scale,
                out_shift,
                outputs=(graph.view(out_buf, (1, img_window, config.patch_output_dim), axis=1, index=w_idx),),
                layer=layer,
            )
    return out_buf
