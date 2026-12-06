"""Dynamic active-prefix Z-Image-Turbo / Z-Image DiT with windowed QKV/FFN and HMFP8 KV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    Gather,
    OperandBinding,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    full,
    greater,
    mul,
    nn,
    reshape,
    silu,
    tanh,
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
from tiiny_export.exporters.image_gen.z_image_turbo.craft.transformer import (
    AxisRopeTable,
    TransformerConfig,
    TransformerFFN,
    TransformerLayer,
    _stage_scaled_eps,
)
from tiiny_export.exporters.image_gen.z_image_turbo.fp16_weight_scaling import _BASE_FP16_SCALES


def _attach_rope_tables(model: nn.Module, config: TransformerConfig, axis_lengths: tuple[int, ...]) -> None:
    for axis, width in enumerate(config.axes_dims):
        for kind, sine in (("cos", False), ("sin", True)):
            setattr(
                model,
                f"rope_{axis}_{kind}",
                DerivedConstant(
                    f"dit.rope.axis{axis}.{kind}",
                    (axis_lengths[axis], width),
                    "float16",
                    AxisRopeTable(axis_lengths[axis], width, config.rope_theta, sine),
                ),
            )


def _gather_rope(
    model: nn.Module, config: TransformerConfig, position_ids: Tensor, length: int
) -> tuple[Tensor, Tensor]:
    cosines, sines = [], []
    for axis, width in enumerate(config.axes_dims):
        indices = reshape(Slice(1, axis, axis + 1)(position_ids), (length,))
        for kind, values in (("cos", cosines), ("sin", sines)):
            table = getattr(model, f"rope_{axis}_{kind}").value()
            values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
    cosine, sine = concat(cosines, -1), concat(sines, -1)
    head_dim = config.dim // config.n_heads
    return (
        reshape(concat((cosine, cosine), -1), (1, length, 1, head_dim)),
        reshape(concat((sine, sine), -1), (1, length, 1, head_dim)),
    )


def _scaled_rows_for_indices(model: nn.Module, prefix: str, indices: Sequence[int]) -> tuple[nn.ParameterBundle, ...]:
    rows = []
    for index in indices:
        block_prefix = f"{prefix}.{index}"
        sq, sk, sv, so, sa, sg, sf, sx = _BASE_FP16_SCALES[block_prefix]
        factors = {
            "attention_norm1.weight": sa,
            "ffn_norm1.weight": sx,
            "attention.to_q.weight": sq / sa,
            "attention.to_k.weight": sk / sa,
            "attention.to_v.weight": sv / sa,
            "attention.to_out.weight": so / sv,
            "feed_forward.w1.weight": 1.0 / sx,
            "feed_forward.w3.weight": sg / sx,
            "feed_forward.w2.weight": sf / sg,
        }
        row = model.weights(logical_prefix=block_prefix, checkpoint_prefix=block_prefix)
        updates = {}
        for item in fields(row):
            binding = getattr(row, item.name)
            operand = OperandBinding.from_recipe(binding.recipe)
            local = operand.parameter.removeprefix(f"{block_prefix}.")
            factor = factors.get(local, 1.0)
            if factor != 1.0:
                checkpoint = replace(
                    operand.checkpoint,
                    transforms=(*operand.checkpoint.transforms, TensorTransform.scale(factor)),
                )
                updates[item.name] = replace(binding, recipe=replace(operand, checkpoint=checkpoint).recipe())
        rows.append(replace(row, **updates) if updates else row)
    return tuple(rows)


class ZImageTimeAndCapEntry(nn.Model):
    def __init__(self, config: TransformerConfig, cap_length: int, axis_lengths: tuple[int, ...], bits: int) -> None:
        self.config = config
        self.cap_length = cap_length
        self.time_in = nn.Linear(256, 1024, bits=bits)
        self.time_out = nn.Linear(1024, config.conditioning_dim, bits=bits)
        self.cap_norm = nn.RMSNorm(config.cap_feat_dim, eps=config.norm_eps)
        self.cap_embed = nn.Linear(config.cap_feat_dim, config.dim, bits=bits)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("t_embedder.mlp.0.weight"),
                "time_in.bias": CheckpointBinding("t_embedder.mlp.0.bias"),
                "time_out.weight": CheckpointBinding("t_embedder.mlp.2.weight"),
                "time_out.bias": CheckpointBinding("t_embedder.mlp.2.bias"),
                "cap_norm.weight": CheckpointBinding("cap_embedder.0.weight"),
                "cap_embed.weight": CheckpointBinding("cap_embedder.1.weight"),
                "cap_embed.bias": CheckpointBinding("cap_embedder.1.bias"),
            }
        )
        _attach_rope_tables(self, config, axis_lengths)

    def forward(
        self, cap_feats: Tensor, cap_position_ids: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        conditioning = self.time_out(silu(self.time_in(timestep)))
        caption = reshape(self.cap_embed(self.cap_norm(cap_feats)), (1, self.cap_length, self.config.dim))
        cap_cos, cap_sin = _gather_rope(self, self.config, cap_position_ids, self.cap_length)
        return caption, conditioning, cap_cos, cap_sin


class ZImageImageRopeStage(nn.Model):
    def __init__(self, config: TransformerConfig, image_tokens: int, axis_lengths: tuple[int, ...]) -> None:
        self.config = config
        self.image_tokens = image_tokens
        _attach_rope_tables(self, config, axis_lengths)

    def forward(self, x_position_ids: Tensor) -> tuple[Tensor, Tensor]:
        return _gather_rope(self, self.config, x_position_ids, self.image_tokens)


class ZImageImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.config = config
        self.window = window
        self.image_embed = nn.Linear(64, config.dim, bits=bits)
        self.set_checkpoint_bindings(
            {
                "image_embed.weight": CheckpointBinding("all_x_embedder.2-1.weight"),
                "image_embed.bias": CheckpointBinding("all_x_embedder.2-1.bias"),
            }
        )

    def forward(self, image_tokens: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        img = reshape(self.image_embed(image_tokens), (1, self.window, self.config.dim))
        return where(keep, img, full((1, 1, 1), 1.0, dtype="float16"))


class ZImageLayerMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.modulation = nn.Linear(config.conditioning_dim, 4 * config.dim, bits=bits)
        self.set_checkpoint_bindings(
            {
                "modulation.weight": CheckpointBinding("adaLN_modulation.0.weight"),
                "modulation.bias": CheckpointBinding("adaLN_modulation.0.bias"),
            }
        )

    def forward(self, conditioning: Tensor) -> Tensor:
        return reshape(self.modulation(conditioning), (1, 1, 4 * self.dim))


class ZImageWindowQKV(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        bits: int,
        *,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.heads = config.n_heads
        self.width = config.dim // config.n_heads
        self.attention_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.attention = nn.Module()
        self.attention.to_q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.attention.to_k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.attention.to_v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.attention.norm_q = nn.RMSNorm(self.width, eps=norm_q_eps)
        self.attention.norm_k = nn.RMSNorm(self.width, eps=norm_k_eps)
        projections = interleaved_to_half_rotate_proj(self.heads, self.width, config.dim)
        norms = interleaved_to_half_rotate_norm(self.width)
        self.set_checkpoint_bindings(
            {
                "attention.to_q.weight": CheckpointBinding("attention.to_q.weight", projections),
                "attention.to_k.weight": CheckpointBinding("attention.to_k.weight", projections),
                "attention.norm_q.weight": CheckpointBinding("attention.norm_q.weight", norms),
                "attention.norm_k.weight": CheckpointBinding("attention.norm_k.weight", norms),
            }
        )

    def forward(
        self, hidden: Tensor, modulation: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        hidden = where(reshape(keep_raw, (1, self.window, 1)), hidden, full((1, 1, 1), 1.0, dtype="float16"))
        scale_attention = add(Slice(-1, 0, self.dim)(modulation), 1.0)
        x = mul(self.attention_norm1(hidden), scale_attention)
        attn = self.attention
        q = attn.norm_q(reshape(attn.to_q(x), (1, self.window, self.heads, self.width)))
        k = attn.norm_k(reshape(attn.to_k(x), (1, self.window, self.heads, self.width)))
        v = transpose(reshape(attn.to_v(x), (1, self.window, self.heads, self.width)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        k = transpose(RoPE()(k, cosine, sine), (0, 2, 1, 3))
        keep_kv = transpose(keep_raw, (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_kv, k, zero), where(keep_kv, v, zero), kv_precision="hmfp8")
        return q, k, v


class ZImageWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
        attention_norm2_eps: float | None = None,
        ffn_norm2_eps: float | None = None,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.attention = nn.Module()
        self.attention.to_out = nn.Linear(config.dim, config.dim, bits=attention_bits, bias=False)
        self.attention_norm2 = nn.RMSNorm(
            config.dim, eps=config.norm_eps if attention_norm2_eps is None else attention_norm2_eps
        )
        self.ffn_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm2 = nn.RMSNorm(config.dim, eps=config.norm_eps if ffn_norm2_eps is None else ffn_norm2_eps)
        self.feed_forward = TransformerFFN(config, ffn_bits)
        self.set_checkpoint_bindings({"attention.to_out.weight": CheckpointBinding("attention.to_out.0.weight")})

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, mask: Tensor) -> Tensor:
        keep_raw = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep_raw, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep_raw, (1, self.window, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        gate_attention = tanh(Slice(-1, self.dim, 2 * self.dim)(modulation))
        scale_mlp = add(Slice(-1, 2 * self.dim, 3 * self.dim)(modulation), 1.0)
        gate_mlp = tanh(Slice(-1, 3 * self.dim, 4 * self.dim)(modulation))
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.dim))
        attended = self.attention.to_out(merged)
        hidden = add(hidden, mul(gate_attention, self.attention_norm2(attended)))
        ff = self.feed_forward(mul(self.ffn_norm1(hidden), scale_mlp))
        result = add(hidden, mul(gate_mlp, self.ffn_norm2(ff)))
        return where(keep, result, one)


class ZImageOutputScale(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.modulation = nn.Linear(config.conditioning_dim, config.dim, bits=bits)
        self.set_checkpoint_bindings(
            {
                "modulation.weight": CheckpointBinding("adaLN_modulation.1.weight"),
                "modulation.bias": CheckpointBinding("adaLN_modulation.1.bias"),
            }
        )

    def forward(self, conditioning: Tensor) -> Tensor:
        return add(reshape(self.modulation(silu(conditioning)), (1, 1, self.dim)), 1.0)


class ZImageWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.norm_final = nn.LayerNorm(config.dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(config.dim, 64, bits=bits)

    def forward(self, hidden: Tensor, scale: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.window, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        out = self.linear(mul(self.norm_final(hidden), scale))
        return where(keep, out, full((1, 1, 1), 0.0, dtype="float16"))


def _stage_with_optional_scaling(
    builder: GraphBuilder,
    model: nn.Module,
    prefix: str,
    indices: Sequence[int],
    *,
    apply_fp16_weight_scaling: bool,
) -> tir.Stage:
    if apply_fp16_weight_scaling:
        return builder.stage(
            model,
            prefix,
            len(indices),
            repeated=True,
            parameter_rows=_scaled_rows_for_indices(model, prefix, indices),
        )
    return builder.stage(model, prefix=prefix, indices=indices)


def build_dynamic_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    rope_extent: tuple[int, int] = (96, 96),
    apply_fp16_weight_scaling: bool = False,
) -> ComponentGraph:
    """Build single-bucket dynamic Z-Image DiT with ``[caption, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Z-Image requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Z-Image requires image_token_capacity to be a positive multiple of 64")
    if apply_fp16_weight_scaling and (config.n_refiner_layers != 2 or config.n_layers != 30):
        raise ValueError("Z-Image Base FP16 scaling requires the validated 2 noise, 2 context and 30 joint blocks")
    axis_lengths = (context_length + 2, rope_extent[0], rope_extent[1])
    if any(length > maximum for length, maximum in zip(axis_lengths, config.axes_lens, strict=True)):
        raise ValueError("requested positions exceed native RoPE axis capacities")

    total_tokens = context_length + image_token_capacity
    window = gcd(total_tokens, 512)
    img_window = gcd(image_token_capacity, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.dim, config.n_heads, config.dim // config.n_heads

    inputs = {
        "input": tir.TensorSpec((image_token_capacity, 64)),
        "cap_feats": tir.TensorSpec((context_length, config.cap_feat_dim)),
        "x_position_ids": tir.TensorSpec((image_token_capacity, 3), "int32"),
        "cap_position_ids": tir.TensorSpec((context_length, 3), "int32"),
        "x_attn_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "cap_attn_mask": tir.TensorSpec((1, 1, 1, context_length)),
        "timestep": tir.TensorSpec((1, 256)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"predict": tir.TensorSpec((1, image_token_capacity, 64))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        x_in,
        cap_feats,
        x_position_ids,
        cap_position_ids,
        x_attn_mask,
        cap_attn_mask,
        timestep,
        active_tokens,
        active_image,
    ) = graph.inputs

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, total_tokens)), name="joint_mask_workspace")

    cap_entry = builder.stage(ZImageTimeAndCapEntry(config, context_length, axis_lengths, bits))
    cap_hidden, conditioning, cap_cos, cap_sin = graph.call(
        cap_entry, cap_feats, cap_position_ids, timestep, outputs=4
    )

    # Context refiner (2 fixed layers on context_length=512).
    caption_eps = (
        _stage_scaled_eps(config, "context_refiner", config.n_refiner_layers) if apply_fp16_weight_scaling else {}
    )
    cap_refiner_model = TransformerLayer(
        config,
        context_length,
        bits,
        modulated=False,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        **caption_eps,
    )
    cap_refiner = _stage_with_optional_scaling(
        builder,
        cap_refiner_model,
        "context_refiner",
        range(config.n_refiner_layers),
        apply_fp16_weight_scaling=apply_fp16_weight_scaling,
    )
    with graph.loop(config.n_refiner_layers) as layer:
        cap_hidden = graph.call(
            cap_refiner,
            cap_hidden,
            cap_attn_mask,
            cap_cos,
            cap_sin,
            conditioning,
            outputs=(cap_hidden,),
            layer=layer,
        )

    copy_stage = builder.stage(CopyHidden())
    graph.call(copy_stage, cap_hidden, outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),))
    graph.call(copy_stage, cap_cos, outputs=(graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),))
    graph.call(copy_stage, cap_sin, outputs=(graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),))
    graph.call(copy_stage, cap_attn_mask, outputs=(graph.view(mask_buf, (1, 1, 1, context_length), axis=3, offset=0),))

    # Image RoPE gather (whole int32 input avoids tiled-view layout mismatch) + windowed image entry.
    img_rope = builder.stage(ZImageImageRopeStage(config, image_token_capacity, axis_lengths))
    graph.call(
        img_rope,
        x_position_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
        ),
    )

    img_state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_refiner_state")
    img_residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_refiner_residual")
    img_entry = builder.stage(ZImageImageWindowEntry(config, img_window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_entry,
                graph.view(x_in, (img_window, 64), axis=0, index=w_idx),
                graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=(graph.view(img_state, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )
    # Full mask copy ensures inactive tail stays -65504 in joint_mask_workspace.
    with graph.loop(image_token_capacity // img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
            outputs=(graph.view(mask_buf, (1, 1, 1, img_window), axis=3, offset=context_length, index=w_idx),),
        )

    # Dynamic noise_refiner (2 layers over active_image).
    img_qkv_shape = (1, heads, image_token_capacity, head_dim)
    img_qkv = tuple(
        graph.buffer(spec, name=f"noise_{label}", native=True)
        for spec, label in zip(
            qkv_workspace_specs(img_qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    img_ctx = graph.buffer(tir.TensorSpec(img_qkv_shape), name="noise_context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=total_tokens)
    attention = replace(
        builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )
    noise_eps = _stage_scaled_eps(config, "noise_refiner", config.n_refiner_layers) if apply_fp16_weight_scaling else {}

    def emit_noise_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        mod_stage = _stage_with_optional_scaling(
            builder,
            ZImageLayerMod(config, bits),
            "noise_refiner",
            indices,
            apply_fp16_weight_scaling=apply_fp16_weight_scaling,
        )
        qkv_model = ZImageWindowQKV(
            config,
            img_window,
            attn_bits,
            norm_q_eps=noise_eps.get("norm_q_eps", 1e-5),
            norm_k_eps=noise_eps.get("norm_k_eps", 1e-5),
        )
        post_model = ZImageWindowPost(
            config,
            img_window,
            attention_bits=attn_bits,
            ffn_bits=mlp_bits,
            attention_norm2_eps=noise_eps.get("attention_norm2_eps"),
            ffn_norm2_eps=noise_eps.get("ffn_norm2_eps"),
        )
        qkv_stage = _stage_with_optional_scaling(
            builder, qkv_model, "noise_refiner", indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
        )
        post_stage = _stage_with_optional_scaling(
            builder, post_model, "noise_refiner", indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
        )
        mod = graph.call(mod_stage, conditioning, outputs=1, layer=layer)
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, img_window, width), axis=1, index=w_idx),
                mod,
                graph.view(cos_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                graph.view(sin_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=tuple(
                    graph.view(buf, (1, heads, img_window, head_dim), axis=2, index=w_idx) for buf in img_qkv
                ),
                layer=layer,
            )
        graph.call(
            attention,
            *img_qkv,
            x_attn_mask,
            active_image,
            outputs=(graph.view(img_ctx, img_qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, img_window, width), axis=1, index=w_idx),
                graph.view(img_ctx, (1, heads, img_window, head_dim), axis=2, index=w_idx),
                mod,
                graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=(graph.view(target, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    refined_img = append_ping_pong_layers(
        graph, (0, config.n_refiner_layers), img_state, img_residual, emit_noise_layer
    )
    with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(refined_img, (1, img_window, width), axis=1, index=w_idx),
            outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
        )

    # Dynamic joint trunk (30 layers over [caption, image] active_tokens).
    qkv_shape = (1, heads, total_tokens, head_dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    joint_eps = _stage_scaled_eps(config, "layers", config.n_layers) if apply_fp16_weight_scaling else {}

    def emit_joint_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        mod_stage = _stage_with_optional_scaling(
            builder,
            ZImageLayerMod(config, bits),
            "layers",
            indices,
            apply_fp16_weight_scaling=apply_fp16_weight_scaling,
        )
        qkv_model = ZImageWindowQKV(
            config,
            window,
            attn_bits,
            norm_q_eps=joint_eps.get("norm_q_eps", 1e-5),
            norm_k_eps=joint_eps.get("norm_k_eps", 1e-5),
        )
        post_model = ZImageWindowPost(
            config,
            window,
            attention_bits=attn_bits,
            ffn_bits=mlp_bits,
            attention_norm2_eps=joint_eps.get("attention_norm2_eps"),
            ffn_norm2_eps=joint_eps.get("ffn_norm2_eps"),
        )
        qkv_stage = _stage_with_optional_scaling(
            builder, qkv_model, "layers", indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
        )
        post_stage = _stage_with_optional_scaling(
            builder, post_model, "layers", indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
        )
        mod = graph.call(mod_stage, conditioning, outputs=1, layer=layer)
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

    hidden = append_ping_pong_layers(graph, (0, config.n_layers), state, residual, emit_joint_layer)

    out_scale = graph.call(
        builder.stage(ZImageOutputScale(config, bits), "all_final_layer.2-1"), conditioning, outputs=1
    )
    predict_buf = graph.buffer(outputs["predict"], name="predict")
    out_stage = builder.stage(ZImageWindowOutput(config, img_window, bits), "all_final_layer.2-1")
    with graph.loop(1) as layer:
        with graph.loop(active_image, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
                outputs=(graph.view(predict_buf, (1, img_window, 64), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        "transformer",
        graph.build({"predict": predict_buf}),
        inputs,
        outputs,
    )
