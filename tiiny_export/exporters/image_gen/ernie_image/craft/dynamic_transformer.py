"""Dynamic active-prefix ERNIE Image DiT with windowed QKV/FFN and HMFP8 KV attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    LayerNorm,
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
from tiiny_export.exporters.image_gen.ernie_image.craft.transformer import (
    ErnieFeedForward,
    ErnieRopeAxisTable,
    TransformerConfig,
)


def _gather_rope(model: nn.Module, position_ids: Tensor, length: int, head_dim: int) -> tuple[Tensor, Tensor]:
    pos_flat = reshape(position_ids, (length, 3))
    idx0 = reshape(Slice(-1, 0, 1)(pos_flat), (length,))
    idx1 = reshape(Slice(-1, 1, 2)(pos_flat), (length,))
    idx2 = reshape(Slice(-1, 2, 3)(pos_flat), (length,))
    cos = reshape(
        concat(
            (
                gather(getattr(model, "rope_cos_0").value(), idx0, dim=0),
                gather(getattr(model, "rope_cos_1").value(), idx1, dim=0),
                gather(getattr(model, "rope_cos_2").value(), idx2, dim=0),
            ),
            dim=-1,
        ),
        (1, length, 1, head_dim),
    )
    sin = reshape(
        concat(
            (
                gather(getattr(model, "rope_sin_0").value(), idx0, dim=0),
                gather(getattr(model, "rope_sin_1").value(), idx1, dim=0),
                gather(getattr(model, "rope_sin_2").value(), idx2, dim=0),
            ),
            dim=-1,
        ),
        (1, length, 1, head_dim),
    )
    return cos, sin


def _attach_rope_tables(model: nn.Module, config: TransformerConfig, axis_lengths: tuple[int, int, int]) -> None:
    for axis, (length, dim) in enumerate(zip(axis_lengths, config.rope_axes_dim, strict=True)):
        setattr(
            model,
            f"rope_cos_{axis}",
            DerivedConstant(
                f"transformer.rope.cos_{axis}",
                (length, dim),
                "float16",
                ErnieRopeAxisTable(length, dim, config.rope_theta, False),
            ),
        )
        setattr(
            model,
            f"rope_sin_{axis}",
            DerivedConstant(
                f"transformer.rope.sin_{axis}",
                (length, dim),
                "float16",
                ErnieRopeAxisTable(length, dim, config.rope_theta, True),
            ),
        )


class ErnieTimeMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.time_linear_1 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.time_linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.adaln_mod = nn.Linear(config.hidden_size, config.hidden_size * 6, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "time_linear_1.weight": CheckpointBinding("time_embedding.linear_1.weight"),
                "time_linear_1.bias": CheckpointBinding("time_embedding.linear_1.bias"),
                "time_linear_2.weight": CheckpointBinding("time_embedding.linear_2.weight"),
                "time_linear_2.bias": CheckpointBinding("time_embedding.linear_2.bias"),
                "adaln_mod.weight": CheckpointBinding("adaLN_modulation.1.weight"),
                "adaln_mod.bias": CheckpointBinding("adaLN_modulation.1.bias"),
            }
        )

    def forward(self, time_proj: Tensor) -> tuple[Tensor, Tensor]:
        cond = self.time_linear_2(silu(self.time_linear_1(time_proj)))
        mod = reshape(self.adaln_mod(silu(cond)), (1, 1, self.hidden_size * 6))
        return cond, mod


class ErnieRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        total_tokens: int,
        axis_lengths: tuple[int, int, int],
    ) -> None:
        self.total_tokens = total_tokens
        self.head_dim = config.head_dim
        _attach_rope_tables(self, config, axis_lengths)

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        return _gather_rope(self, position_ids, self.total_tokens, self.head_dim)


class ErnieTextEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        context_length: int,
        bits: int,
    ) -> None:
        self.context_length = context_length
        self.text_proj = (
            nn.Linear(config.text_in_dim, config.hidden_size, bits=bits, bias=False)
            if config.text_in_dim != config.hidden_size
            else None
        )
        if self.text_proj is not None:
            self.set_checkpoint_bindings({"text_proj.weight": CheckpointBinding("text_proj.weight")})

    def forward(self, text_bth: Tensor, mask: Tensor) -> Tensor:
        txt = text_bth if self.text_proj is None else self.text_proj(text_bth)
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.context_length, 1))
        return where(keep, txt, full((1, 1, 1), 1.0, dtype="float16"))


class ErnieImageWindowEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        window: int,
        bits: int,
    ) -> None:
        self.window = window
        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "x_embedder.weight": CheckpointBinding(
                    "x_embedder.proj.weight", (TensorTransform("reshape", (config.hidden_size, config.in_channels)),)
                ),
                "x_embedder.bias": CheckpointBinding("x_embedder.proj.bias"),
            }
        )

    def forward(self, image_tokens: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        img = self.x_embedder(where(keep, image_tokens, full((1, 1, 1), 0.0, dtype="float16")))
        return where(keep, img, full((1, 1, 1), 1.0, dtype="float16"))


class ErnieWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.hidden_size = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        d = config.hidden_size
        self.adaLN_sa_ln = nn.RMSNorm(d, eps=config.eps)
        self.self_attention = nn.Module()
        self.self_attention.to_q = nn.Linear(d, d, bits=bits, bias=False)
        self.self_attention.to_k = nn.Linear(d, d, bits=bits, bias=False)
        self.self_attention.to_v = nn.Linear(d, d, bits=bits, bias=False)
        self.self_attention.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None
        self.self_attention.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps) if config.qk_layernorm else None

    def forward(
        self, hidden: Tensor, mod: Tensor, cos: Tensor, sin: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = self.hidden_size
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        hidden = where(reshape(keep_raw, (1, self.window, 1)), hidden, full((1, 1, 1), 1.0, dtype="float16"))
        shift_msa = Slice(-1, 0, d)(mod)
        scale_msa = Slice(-1, d, 2 * d)(mod)
        sa_in = add(mul(self.adaLN_sa_ln(hidden), add(scale_msa, 1.0)), shift_msa)
        attn = self.self_attention
        q = reshape(attn.to_q(sa_in), (1, self.window, self.heads, self.head_dim))
        k = reshape(attn.to_k(sa_in), (1, self.window, self.heads, self.head_dim))
        v = transpose(reshape(attn.to_v(sa_in), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 1, 3))
        keep_kv = transpose(keep_raw, (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_kv, k, zero), where(keep_kv, v, zero), kv_precision="hmfp8")
        return q, k, v


class ErnieWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.window = window
        self.hidden_size = config.hidden_size
        d = config.hidden_size
        self.self_attention = nn.Module()
        self.self_attention.to_out = nn.Linear(d, d, bits=attention_bits, bias=False)
        self.adaLN_mlp_ln = nn.RMSNorm(d, eps=config.eps)
        self.mlp = ErnieFeedForward(config, ffn_bits)
        self.set_checkpoint_bindings(
            {"self_attention.to_out.weight": CheckpointBinding("self_attention.to_out.0.weight")}
        )

    def forward(self, hidden: Tensor, context: Tensor, mod: Tensor, mask: Tensor) -> Tensor:
        d = self.hidden_size
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep_raw, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep_raw, (1, self.window, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        gate_msa = Slice(-1, 2 * d, 3 * d)(mod)
        shift_mlp = Slice(-1, 3 * d, 4 * d)(mod)
        scale_mlp = Slice(-1, 4 * d, 5 * d)(mod)
        gate_mlp = Slice(-1, 5 * d, 6 * d)(mod)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.self_attention.to_out(merged)))
        mlp_in = add(mul(self.adaLN_mlp_ln(hidden), add(scale_mlp, 1.0)), shift_mlp)
        result = add(hidden, mul(gate_mlp, self.mlp(mlp_in)))
        return where(keep, result, one)


class ErnieOutputMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.final_norm_linear = nn.Linear(config.hidden_size, config.hidden_size * 2, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "final_norm_linear.weight": CheckpointBinding("final_norm.linear.weight"),
                "final_norm_linear.bias": CheckpointBinding("final_norm.linear.bias"),
            }
        )

    def forward(self, cond: Tensor) -> tuple[Tensor, Tensor]:
        d = self.hidden_size
        mod = reshape(self.final_norm_linear(cond), (1, 1, 2 * d))
        return Slice(-1, 0, d)(mod), Slice(-1, d, 2 * d)(mod)


class ErnieWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.window = window
        self.eps = config.eps
        self.final_linear = nn.Linear(config.hidden_size, config.out_channels, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "final_linear.weight": CheckpointBinding("final_linear.weight"),
                "final_linear.bias": CheckpointBinding("final_linear.bias"),
            }
        )

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        normed = LayerNorm(self.hidden_size, eps=self.eps, force_fp32=True)(hidden)
        out = self.final_linear(add(mul(normed, add(scale, 1.0)), shift))
        return where(keep, out, full((1, 1, 1), 0.0, dtype="float16"))


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    max_position_size: tuple[int, int] = (1536, 1536),
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    qkv_window: int | None = None,
    post_window: int | None = None,
    attention_tiles: tuple[int, int] | None = None,
    head_tile: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic ERNIE Image DiT with ``[text, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic ERNIE Image requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic ERNIE Image requires image_token_capacity to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity
    qw = gcd(total_tokens, 512) if qkv_window is None else qkv_window
    pw = gcd(total_tokens, 512) if post_window is None else post_window
    if total_tokens % qw or total_tokens % pw:
        raise ValueError(f"total_tokens={total_tokens} must be divisible by qw={qw} and pw={pw}")
    img_window = gcd(image_token_capacity, 512)
    max_pos_h, max_pos_w = max_position_size
    axis_lengths = (context_length + 1, max_pos_h // 16, max_pos_w // 16)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim

    inputs = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "text_bth": tir.TensorSpec((1, context_length, config.text_in_dim)),
        "time_proj": tir.TensorSpec((1, width)),
        "position_ids": tir.TensorSpec((1, total_tokens, 3), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"output_sample": tir.TensorSpec((1, image_token_capacity, config.out_channels))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    image_tokens_in, text_bth, time_proj, position_ids, attention_mask, active_tokens, active_image = graph.inputs

    cond, mod = graph.call(builder.stage(ErnieTimeMod(config, bits)), time_proj, outputs=2)

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, dim)), name="rope_sin_workspace")

    rope_stage = builder.stage(
        ErnieRopeStage(config, total_tokens=total_tokens, axis_lengths=axis_lengths)
    )
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, total_tokens, 1, dim), axis=1, offset=0),
            graph.view(sin_buf, (1, total_tokens, 1, dim), axis=1, offset=0),
        ),
    )

    text_entry = builder.stage(ErnieTextEntry(config, context_length=context_length, bits=bits))
    graph.call(
        text_entry,
        text_bth,
        graph.view(attention_mask, (1, 1, 1, context_length), axis=3, offset=0),
        outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),),
    )

    img_entry = builder.stage(ErnieImageWindowEntry(config, window=img_window, bits=bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as window:
            graph.call(
                img_entry,
                graph.view(image_tokens_in, (1, img_window, config.in_channels), axis=1, index=window),
                graph.view(attention_mask, (1, 1, 1, img_window), axis=3, offset=context_length, index=window),
                outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=window),),
                layer=layer,
            )

    qkv_shape = (1, heads, total_tokens, dim)
    qkv = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    default_tiles, default_head_tile = preferred_static_attention_config(heads, dim, capacity=total_tokens)
    resolved_tiles = default_tiles if attention_tiles is None else attention_tiles
    resolved_head_tile = default_head_tile if head_tile is None else head_tile
    attention = replace(
        builder.stage(StaticAttentionStage(tiles=resolved_tiles, head_tile=resolved_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        qkv_stage = builder.stage(ErnieWindowQKV(config, qw, attn_bits), prefix="layers", indices=indices)
        post_stage = builder.stage(
            ErnieWindowPost(config, pw, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="layers",
            indices=indices,
        )
        with graph.loop(active_tokens, capacity=total_tokens // qw, tile=qw) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=window),
                mod,
                graph.view(cos_buf, (1, qw, 1, dim), axis=1, index=window),
                graph.view(sin_buf, (1, qw, 1, dim), axis=1, index=window),
                graph.view(attention_mask, (1, 1, 1, qw), axis=3, index=window),
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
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
        with graph.loop(active_tokens, capacity=total_tokens // pw, tile=pw) as window:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                mod,
                graph.view(attention_mask, (1, 1, 1, pw), axis=3, index=window),
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_scale, out_shift = graph.call(builder.stage(ErnieOutputMod(config, bits)), cond, outputs=2)
    output_buf = graph.buffer(outputs["output_sample"], name="output_sample")
    out_stage = builder.stage(ErnieWindowOutput(config, img_window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as window:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=window),
                out_scale,
                out_shift,
                graph.view(attention_mask, (1, 1, 1, img_window), axis=3, offset=context_length, index=window),
                outputs=(graph.view(output_buf, (1, img_window, config.out_channels), axis=1, index=window),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        "transformer",
        graph.build({"output_sample": output_buf}),
        inputs,
        outputs,
    )
