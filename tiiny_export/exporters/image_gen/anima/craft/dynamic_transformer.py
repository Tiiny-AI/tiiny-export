"""Dynamic active-prefix Anima Cosmos DiT with windowed self-attn, cross-attn, and FFN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    LayerNorm,
    QuantizationPolicy,
    RoPE,
    Slice,
    Tensor,
    WeightQuantization,
    add,
    concat,
    gather,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers
from tiiny_export.exporters.image_gen.anima.craft.transformer import (
    DEFAULT_STREAM_SCALE,
    CosmosFFN,
    CosmosRopeAxisTable,
    TransformerConfig,
    _scale_transforms,
)


class AnimaTimePrep(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.t_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)
        self.t_linear_2 = nn.Linear(config.hidden_size, config.hidden_size * 3, bits=bits, bias=False)
        self.t_norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.set_checkpoint_bindings(
            {
                "t_linear_1.weight": CheckpointBinding("core.time_embed.t_embedder.linear_1.weight"),
                "t_linear_2.weight": CheckpointBinding("core.time_embed.t_embedder.linear_2.weight"),
                "t_norm.weight": CheckpointBinding("core.time_embed.norm.weight"),
            }
        )

    def forward(self, timesteps_proj: Tensor) -> tuple[Tensor, Tensor]:
        return self.t_norm(timesteps_proj), self.t_linear_2(silu(self.t_linear_1(timesteps_proj)))


class AnimaRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        max_position_t: int,
        max_position_h: int,
        max_position_w: int,
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.attention_head_dim
        dim_t, dim_h, dim_w = config.rope_dims
        ntk_t, ntk_h, ntk_w = config.ntk_factors

        self.rope_t_cos = DerivedConstant(
            "transformer.rope.t_cos",
            (max_position_t, dim_t // 2),
            "float16",
            CosmosRopeAxisTable(max_position_t, dim_t, ntk_t, False),
        )
        self.rope_t_sin = DerivedConstant(
            "transformer.rope.t_sin",
            (max_position_t, dim_t // 2),
            "float16",
            CosmosRopeAxisTable(max_position_t, dim_t, ntk_t, True),
        )
        self.rope_h_cos = DerivedConstant(
            "transformer.rope.h_cos",
            (max_position_h, dim_h // 2),
            "float16",
            CosmosRopeAxisTable(max_position_h, dim_h, ntk_h, False),
        )
        self.rope_h_sin = DerivedConstant(
            "transformer.rope.h_sin",
            (max_position_h, dim_h // 2),
            "float16",
            CosmosRopeAxisTable(max_position_h, dim_h, ntk_h, True),
        )
        self.rope_w_cos = DerivedConstant(
            "transformer.rope.w_cos",
            (max_position_w, dim_w // 2),
            "float16",
            CosmosRopeAxisTable(max_position_w, dim_w, ntk_w, False),
        )
        self.rope_w_sin = DerivedConstant(
            "transformer.rope.w_sin",
            (max_position_w, dim_w // 2),
            "float16",
            CosmosRopeAxisTable(max_position_w, dim_w, ntk_w, True),
        )

    def forward(self, image_position_ids: Tensor) -> tuple[Tensor, Tensor]:
        pos_flat = reshape(image_position_ids, (self.total_tokens, 3))
        idx_t = reshape(Slice(-1, 0, 1)(pos_flat), (self.total_tokens,))
        idx_h = reshape(Slice(-1, 1, 2)(pos_flat), (self.total_tokens,))
        idx_w = reshape(Slice(-1, 2, 3)(pos_flat), (self.total_tokens,))

        t_cos = gather(self.rope_t_cos.value(), idx_t, dim=0)
        h_cos = gather(self.rope_h_cos.value(), idx_h, dim=0)
        w_cos = gather(self.rope_w_cos.value(), idx_w, dim=0)
        t_sin = gather(self.rope_t_sin.value(), idx_t, dim=0)
        h_sin = gather(self.rope_h_sin.value(), idx_h, dim=0)
        w_sin = gather(self.rope_w_sin.value(), idx_w, dim=0)

        cos_cat = concat((t_cos, h_cos, w_cos, t_cos, h_cos, w_cos), dim=-1)
        sin_cat = concat((t_sin, h_sin, w_sin, t_sin, h_sin, w_sin), dim=-1)
        cos = reshape(cos_cat, (1, self.total_tokens, 1, self.head_dim))
        sin = reshape(sin_cat, (1, self.total_tokens, 1, self.head_dim))
        return cos, sin


class AnimaImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, *, bits: int, stream_scale: float) -> None:
        patch_prec = None if config.patch_in_dim % 64 else QuantizationPolicy(weights=WeightQuantization(bits=bits))
        self.patch_proj = nn.Linear(config.patch_in_dim, config.hidden_size, precision=patch_prec, bias=False)
        self.set_checkpoint_bindings(
            {
                "patch_proj.weight": CheckpointBinding(
                    "core.patch_embed.proj.weight", _scale_transforms(stream_scale)
                ),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return self.patch_proj(image_tokens)


class AnimaLayerSetup(nn.Model):
    """Per-layer AdaLN modulation + text cross-attention K/V projection (once per layer)."""

    def __init__(self, config: TransformerConfig, text_tokens: int, *, bits: int, attention_bits: int) -> None:
        self.text_tokens = text_tokens
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        d, lora = config.hidden_size, config.adaln_lora_dim
        for name in ("norm1", "norm2", "norm3"):
            mod = nn.Module()
            mod.linear_1 = nn.Linear(d, lora, bits=bits, bias=False)
            mod.linear_2 = nn.Linear(lora, 3 * d, bits=bits, bias=False)
            setattr(self, name, mod)
        self.attn2 = nn.Module()
        self.attn2.to_k = nn.Linear(config.text_embed_dim, d, bits=attention_bits, bias=False)
        self.attn2.to_v = nn.Linear(config.text_embed_dim, d, bits=attention_bits, bias=False)
        self.attn2.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(
        self, context: Tensor, embedded_t: Tensor, temb: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        t = silu(embedded_t)
        mod1 = add(self.norm1.linear_2(self.norm1.linear_1(t)), temb)
        mod2 = add(self.norm2.linear_2(self.norm2.linear_1(t)), temb)
        mod3 = add(self.norm3.linear_2(self.norm3.linear_1(t)), temb)
        ck = self.attn2.norm_k(
            reshape(self.attn2.to_k(context), (1, self.text_tokens, self.heads, self.head_dim))
        )
        ck = transpose(ck, (0, 2, 3, 1))
        cv = transpose(
            reshape(self.attn2.to_v(context), (1, self.text_tokens, self.heads, self.head_dim)), (0, 2, 1, 3)
        )
        return mod1, mod2, mod3, ck, cv


class AnimaSelfWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.hidden_size
        d = self.dim
        self.attn1 = nn.Module()
        self.attn1.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.attn1.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.attn1.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.attn1.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.attn1.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, hidden: Tensor, mod1: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d, h, hd, w = self.dim, self.heads, self.head_dim, self.window
        shift = Slice(-1, 0, d)(mod1)
        scale = Slice(-1, d, 2 * d)(mod1)
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), add(scale, 1.0)), shift)
        q = self.attn1.norm_q(reshape(self.attn1.to_q(normed), (1, w, h, hd)))
        k = self.attn1.norm_k(reshape(self.attn1.to_k(normed), (1, w, h, hd)))
        v = transpose(reshape(self.attn1.to_v(normed), (1, w, h, hd)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), hd**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class AnimaWindowPostCrossFFN(nn.Model):
    """Windowed self-attention output projection + in-window cross-attention + FFN."""

    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
        stream_scale: float,
    ) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.hidden_size
        d = self.dim
        self.attn1 = nn.Module()
        self.attn1.to_out = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.attn1.set_checkpoint_bindings(
            {"to_out.weight": CheckpointBinding("to_out.0.weight", _scale_transforms(stream_scale))}
        )
        self.attn2 = nn.Module()
        self.attn2.to_q = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.attn2.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.attn2.to_out = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.attn2.set_checkpoint_bindings(
            {"to_out.weight": CheckpointBinding("to_out.0.weight", _scale_transforms(stream_scale))}
        )
        self.ff = CosmosFFN(config, ffn_bits, stream_scale)

    def forward(
        self,
        hidden: Tensor,
        self_ctx: Tensor,
        mod1: Tensor,
        mod2: Tensor,
        mod3: Tensor,
        cross_k: Tensor,
        cross_v: Tensor,
    ) -> Tensor:
        d, h, hd, w = self.dim, self.heads, self.head_dim, self.window
        gate1 = Slice(-1, 2 * d, 3 * d)(mod1)
        self_out = self.attn1.to_out(reshape(transpose(self_ctx, (0, 2, 1, 3)), (1, w, d)))
        hidden = add(hidden, mul(gate1, self_out))

        shift2 = Slice(-1, 0, d)(mod2)
        scale2 = Slice(-1, d, 2 * d)(mod2)
        gate2 = Slice(-1, 2 * d, 3 * d)(mod2)
        norm2 = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), add(scale2, 1.0)), shift2)
        q2 = self.attn2.norm_q(reshape(self.attn2.to_q(norm2), (1, w, h, hd)))
        q2 = mul(transpose(q2, (0, 2, 1, 3)), hd**-0.5)
        probs = softmax(matmul(q2, cross_k, precision=HMFP(8, 8)), dim=-1)
        cross_ctx = matmul(probs, cross_v, precision=HMFP(8, 8))
        cross_out = self.attn2.to_out(reshape(transpose(cross_ctx, (0, 2, 1, 3)), (1, w, d)))
        hidden = add(hidden, mul(gate2, cross_out))

        shift3 = Slice(-1, 0, d)(mod3)
        scale3 = Slice(-1, d, 2 * d)(mod3)
        gate3 = Slice(-1, 2 * d, 3 * d)(mod3)
        norm3 = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), add(scale3, 1.0)), shift3)
        return add(hidden, mul(gate3, self.ff(norm3)))


class AnimaOutputMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.linear_1 = nn.Linear(config.hidden_size, config.adaln_lora_dim, bits=bits, bias=False)
        self.linear_2 = nn.Linear(config.adaln_lora_dim, config.hidden_size * 2, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "linear_1.weight": CheckpointBinding("core.norm_out.linear_1.weight"),
                "linear_2.weight": CheckpointBinding("core.norm_out.linear_2.weight"),
            }
        )

    def forward(self, embedded_t: Tensor, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        mod = add(self.linear_2(self.linear_1(silu(embedded_t))), Slice(-1, 0, 2 * d)(temb))
        return Slice(-1, 0, d)(mod), Slice(-1, d, 2 * d)(mod)


class AnimaWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.hidden_size
        self.proj_out = nn.Linear(config.hidden_size, config.patch_out_dim, bits=bits, bias=False)
        self.set_checkpoint_bindings({"proj_out.weight": CheckpointBinding("core.proj_out.weight")})

    def forward(self, hidden: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        normed = LayerNorm(self.dim, eps=1e-6, force_fp32=True)(hidden)
        return self.proj_out(add(mul(normed, add(scale, 1.0)), shift))


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    max_position_size: tuple[int, int] = (1536, 1536),
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    stream_scale: float = DEFAULT_STREAM_SCALE,
) -> ComponentGraph:
    """Build single-bucket dynamic Anima Cosmos DiT with active-prefix windowed blocks."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Anima requires image_token_capacity to be a positive multiple of 64")
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Anima requires context_length to be a positive multiple of 64")
    window = gcd(image_token_capacity, 512)
    max_pos_h, max_pos_w = max_position_size
    max_position_h = max(1, max_pos_h // 16)
    max_position_w = max(1, max_pos_w // 16)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim

    inputs = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.patch_in_dim)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.text_embed_dim)),
        "timesteps_proj": tir.TensorSpec((1, 1, width)),
        "image_position_ids": tir.TensorSpec((1, image_token_capacity, 3), "int32"),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"output_sample": tir.TensorSpec((1, image_token_capacity, config.patch_out_dim))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        image_tokens_in,
        encoder_hidden_states,
        timesteps_proj,
        image_position_ids,
        image_attention_mask,
        active_tokens,
    ) = graph.inputs

    embedded_t, temb = graph.call(builder.stage(AnimaTimePrep(config, bits)), timesteps_proj, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, image_token_capacity, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, image_token_capacity, 1, head_dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        AnimaRopeStage(
            config,
            total_tokens=image_token_capacity,
            max_position_t=1,
            max_position_h=max_position_h,
            max_position_w=max_position_w,
        )
    )
    graph.call(
        rope_stage,
        image_position_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=0),
        ),
    )

    entry_stage = builder.stage(AnimaImageWindowEntry(config, bits=bits, stream_scale=stream_scale))
    graph.call(
        entry_stage,
        image_tokens_in,
        outputs=(graph.view(state, (1, image_token_capacity, width), axis=1, offset=0),),
    )

    qkv_shape = (1, heads, image_token_capacity, head_dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=image_token_capacity)
    attention = replace(
        builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        setup_stage = builder.stage(
            AnimaLayerSetup(config, context_length, bits=bits, attention_bits=attn_bits),
            prefix="core.transformer_blocks",
            indices=indices,
        )
        qkv_stage = builder.stage(
            AnimaSelfWindowQKV(config, window, attn_bits), prefix="core.transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            AnimaWindowPostCrossFFN(
                config, window, attention_bits=attn_bits, ffn_bits=mlp_bits, stream_scale=stream_scale
            ),
            prefix="core.transformer_blocks",
            indices=indices,
        )
        mod1, mod2, mod3, cross_k, cross_v = graph.call(
            setup_stage, encoder_hidden_states, embedded_t, temb, outputs=5, layer=layer
        )
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                mod1,
                graph.view(cos_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, window, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            image_attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, window, head_dim), axis=2, index=w_idx),
                mod1,
                mod2,
                mod3,
                cross_k,
                cross_v,
                outputs=(graph.view(target, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_shift, out_scale = graph.call(builder.stage(AnimaOutputMod(config, bits)), embedded_t, temb, outputs=2)
    out_buf = graph.buffer(outputs["output_sample"], name="output_sample")
    out_stage = builder.stage(AnimaWindowOutput(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, window, width), axis=1, index=w_idx),
                out_shift,
                out_scale,
                outputs=(graph.view(out_buf, (1, window, config.patch_out_dim), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        "transformer",
        graph.build({"output_sample": out_buf}),
        inputs,
        outputs,
    )
