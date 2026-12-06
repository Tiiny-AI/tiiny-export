"""Active-prefix Flux3 streams with windowed parallel attention/FFN and packed KV."""

from collections.abc import Sequence
from dataclasses import replace
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import RoPE, Tensor, add, full, greater, mul, nn, reshape, transpose, where
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import CopyHidden, append_ping_pong_layers, copy_windowed_prefix
from tiiny_export.exporters.image_gen.flux3_klein.craft.transformer import (
    Flux3AttentionOut,
    Flux3AttentionQKV,
    Flux3EarlyModulation,
    Flux3FeedForward,
    Flux3InputProjection,
    Flux3JointModulationSelect,
    Flux3OutputHead,
    Flux3StreamTail,
    Flux3StreamTimeEmbedder,
    TransformerConfig,
    dit_layer_norm,
)
from tiiny_export.exporters.image_gen.flux3_klein.specs import RESIDUAL_SCALE, SPLIT_MODE_SLOTS


def _validate_capacity(tokens, residual_scale):
    if type(tokens) is not int or tokens <= 0 or tokens % 64:
        raise ValueError("dynamic token capacity must be a positive multiple of 64")
    if residual_scale <= 0:
        raise ValueError("residual_scale must be positive")


class WindowProjection(Flux3InputProjection):
    def __init__(self, config, tokens, *, mode, residual_scale, bits):
        super().__init__(config, mode=mode, residual_scale=residual_scale, bits=bits)
        self.tokens = tokens

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        keep = transpose(greater(mask, FP16_MASK_FLOOR), (0, 3, 1, 2))
        keep = reshape(keep, (1, self.tokens, 1))
        tokens = where(keep, tokens, full((1, 1, 1), 1.0, dtype="float16"))
        return tokens if self.input_projection is None else self.input_projection(tokens)


class StreamModulation(Flux3EarlyModulation):
    pass


class WindowQKV(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        del ffn_bits
        self.tokens = tokens
        self.layer_norm = dit_layer_norm(config, residual_scale)
        self.attention = Flux3AttentionQKV(
            config,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.set_checkpoint_bindings(
            {f"attention.{k}": v for k, v in Flux3AttentionQKV.binding_map(config).items()}
        )

    def forward(
        self, hidden: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor, shift: Tensor, scale: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        keep = greater(mask, FP16_MASK_FLOOR)
        hidden = where(reshape(keep, (1, self.tokens, 1)), hidden, full((1, 1, 1), 1.0, dtype="float16"))
        normalized = add(mul(self.layer_norm(hidden), add(scale, 1.0)), shift)
        attn = self.attention
        q = attn.query_norm(reshape(attn.q_proj(normalized), (1, self.tokens, attn.heads, attn.head_dim)))
        k = attn.key_norm(reshape(attn.k_proj(normalized), (1, self.tokens, attn.heads, attn.head_dim)))
        v = transpose(reshape(attn.v_proj(normalized), (1, self.tokens, attn.heads, attn.head_dim)), (0, 2, 1, 3))
        q = mul(transpose(RoPE()(q, cosine, sine), (0, 2, 1, 3)), attn.head_dim**-0.5)
        k = transpose(RoPE()(k, cosine, sine), (0, 2, 1, 3))
        keep = transpose(keep, (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep, k, zero), where(keep, v, zero), kv_precision="hmfp8")
        return q, k, v


class WindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.tokens = tokens
        self.layer_norm = dit_layer_norm(config, residual_scale)
        self.attention = Flux3AttentionOut(
            config,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.feed_forward = Flux3FeedForward(
            config,
            bits=bits if ffn_bits is None else ffn_bits,
        )
        self.set_checkpoint_bindings(
            {
                **{f"attention.{k}": v for k, v in Flux3AttentionOut.binding_map(residual_scale).items()},
                **{f"feed_forward.{k}": v for k, v in Flux3FeedForward.binding_map(config, residual_scale).items()},
            }
        )

    def forward(
        self, hidden: Tensor, context: Tensor, mask: Tensor, shift: Tensor, scale: Tensor, gate: Tensor
    ) -> Tensor:
        keep = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep, (1, self.tokens, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        normalized = add(mul(self.layer_norm(hidden), add(scale, 1.0)), shift)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.tokens, self.attention.hidden))
        # Flux3 branches share AdaLN; FFN does not consume the attention residual.
        delta = add(self.attention.attn_out(merged), self.feed_forward(normalized))
        return where(keep, add(hidden, mul(gate, delta)), one)


class JointQKV(WindowQKV):
    def __init__(self, config, tokens, **kwargs):
        super().__init__(config, tokens, **kwargs)
        self.select = Flux3JointModulationSelect()

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        selector: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        shift, scale, _ = self.select(selector, shift, scale, gate)
        return super().forward(hidden, cosine, sine, mask, shift, scale)


class JointPost(WindowPost):
    def __init__(self, config, tokens, **kwargs):
        super().__init__(config, tokens, **kwargs)
        self.select = Flux3JointModulationSelect()

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        mask: Tensor,
        selector: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
    ) -> Tensor:
        shift, scale, gate = self.select(selector, shift, scale, gate)
        return super().forward(hidden, context, mask, shift, scale, gate)


def _append_trunk(
    graph, bindings, config, hidden, active, tokens, prefix, depth, modulation, joint, options, *, prepared=False
):
    width, heads, dim = config.hidden, config.heads, config.head_dim
    qw, pw = gcd(tokens, 1024), gcd(tokens, 512)
    shape = (1, tokens, width)
    state = hidden if prepared else graph.buffer(tir.TensorSpec(shape), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(shape), name="residual_workspace")
    if not prepared:
        copy_windowed_prefix(
            graph,
            bindings.stage(CopyHidden()),
            hidden,
            state,
            active,
            capacity=tokens,
            window_size=pw,
            window_shape=(1, pw, width),
        )
    qkv_shape = (1, heads, tokens, dim)
    qkv = tuple(
        graph.buffer(spec, name=name, native=True)
        for spec, name in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=(512, 1024))), native_io=True, codegen_backend="cpp-v2"
    )

    def values(window, size):
        if not joint:
            return modulation
        selector = graph.view(graph.input("mode_selector"), (1, size, SPLIT_MODE_SLOTS), axis=1, index=window)
        return (selector, *modulation)

    def emit(source: Any, target: Any, indices: Sequence[int], layer: Any):
        project = bindings.stage(
            (JointQKV if joint else WindowQKV)(config, qw, **options), prefix=prefix, indices=indices
        )
        post = bindings.stage(
            (JointPost if joint else WindowPost)(config, pw, **options), prefix=prefix, indices=indices
        )
        with graph.loop(active, capacity=tokens // qw, tile=qw) as window:
            modulation_inputs = values(window, qw) if joint else modulation[:2]
            graph.call(
                project,
                graph.view(source, (1, qw, width), axis=1, index=window),
                *(
                    graph.view(graph.input(name), (1, qw, 1, dim), axis=1, index=window)
                    for name in ("rope_cos", "rope_sin")
                ),
                graph.view(graph.input("attention_mask"), (1, 1, 1, qw), axis=3, index=window),
                *modulation_inputs,
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            graph.input("attention_mask"),
            active,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active, capacity=tokens // pw, tile=pw) as window:
            graph.call(
                post,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                graph.view(graph.input("attention_mask"), (1, 1, 1, pw), axis=3, index=window),
                *values(window, pw),
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    return append_ping_pong_layers(graph, (0, depth), state, residual, emit)


def build_dynamic_stream(
    config: TransformerConfig,
    *,
    mode,
    tokens,
    bits=8,
    residual_scale=RESIDUAL_SCALE,
    attention_bits=None,
    ffn_bits=None,
):
    _validate_capacity(tokens, residual_scale)
    component = f"transformer_{mode}_stream"
    mod_key = {"image": "image", "reference": "image_cond", "text": "txt"}[mode]
    in_dim = (
        config.hidden
        if mode == "text"
        else (config.in_channels_image if mode == "image" else config.in_channels_reference)
    )
    inputs = {
        "tokens": tir.TensorSpec((1, tokens, in_dim)),
        "timestep_frequency": tir.TensorSpec((3, config.timestep_channels)),
        "rope_cos": tir.TensorSpec((1, tokens, 1, config.head_dim)),
        "rope_sin": tir.TensorSpec((1, tokens, 1, config.head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    active = graph.input("active_tokens")
    vec = graph.call(
        bindings.stage(Flux3StreamTimeEmbedder(config, mode=mode, bits=bits)),
        graph.input("timestep_frequency"),
        outputs=1,
    )
    modulation = graph.call(
        bindings.stage(StreamModulation(config, mode=mode, bits=bits), prefix=f"stream.{mod_key}"), vec, outputs=3
    )
    hidden = graph.buffer(tir.TensorSpec((1, tokens, config.hidden)), name="projected_tokens")
    window = gcd(tokens, 512)
    projection = bindings.stage(
        WindowProjection(config, window, mode=mode, bits=bits, residual_scale=residual_scale),
        prefix=f"stream.{mod_key}",
    )
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=tokens // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(graph.input("tokens"), (1, window, in_dim), axis=1, index=index),
                graph.view(graph.input("attention_mask"), (1, 1, 1, window), axis=3, index=index),
                outputs=(graph.view(hidden, (1, window, config.hidden), axis=1, index=index),),
                layer=layer,
            )
    prefix = "txt_mode_blocks" if mode == "text" else f"content_mode_blocks.{mod_key}"
    options = dict(bits=bits, residual_scale=residual_scale, attention_bits=attention_bits, ffn_bits=ffn_bits)
    hidden = _append_trunk(
        graph, bindings, config, hidden, active, tokens, prefix, config.depth, modulation, False, options, prepared=True
    )
    shift, scale, gate = graph.call(
        bindings.stage(Flux3StreamTail(config, mode=mode, bits=bits), prefix=f"stream_tail.{mod_key}"), vec, outputs=3
    )
    outputs = {
        "hidden_states": tir.TensorSpec((1, tokens, config.hidden)),
        **{name: tir.TensorSpec((1, 1, config.hidden)) for name in ("shift", "scale", "gate", "time_vector")},
    }
    return bindings.finish(
        f"{component}_dynamic_{tokens}",
        component,
        graph.build(dict(hidden_states=hidden, shift=shift, scale=scale, gate=gate, time_vector=vec)),
        inputs,
        outputs,
    )


def build_dynamic_joint(
    config: TransformerConfig, *, tokens, bits=8, residual_scale=RESIDUAL_SCALE, attention_bits=None, ffn_bits=None
):
    _validate_capacity(tokens, residual_scale)
    inputs = {
        "hidden_states": tir.TensorSpec((1, tokens, config.hidden)),
        **{name: tir.TensorSpec((1, tokens, 1, config.head_dim)) for name in ("rope_cos", "rope_sin")},
        "attention_mask": tir.TensorSpec((1, 1, 1, tokens)),
        "mode_selector": tir.TensorSpec((1, tokens, SPLIT_MODE_SLOTS)),
        **{name: tir.TensorSpec((1, SPLIT_MODE_SLOTS, config.hidden)) for name in ("shift", "scale", "gate")},
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"mode_selector": "4W32C"})
    options = dict(bits=bits, residual_scale=residual_scale, attention_bits=attention_bits, ffn_bits=ffn_bits)
    hidden = _append_trunk(
        graph,
        bindings,
        config,
        graph.input("hidden_states"),
        graph.input("active_tokens"),
        tokens,
        "single_blocks",
        config.depth_single,
        tuple(graph.input(name) for name in ("shift", "scale", "gate")),
        True,
        options,
    )
    return bindings.finish(
        f"transformer_joint_dynamic_{tokens}",
        "transformer_joint",
        graph.build({"hidden_states_out": hidden}),
        inputs,
        {"hidden_states_out": inputs["hidden_states"]},
    )


class WindowOutput(Flux3OutputHead):
    def __init__(self, config, tokens, **kwargs):
        super().__init__(config, **kwargs)
        self.tokens = tokens

    def forward(self, hidden: Tensor, vec: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.tokens, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        return super().forward(hidden, vec)


def build_dynamic_output(config: TransformerConfig, *, tokens, bits=8, residual_scale=RESIDUAL_SCALE):
    _validate_capacity(tokens, residual_scale)
    inputs = {
        "hidden_states": tir.TensorSpec((1, tokens, config.hidden)),
        "time_vector": tir.TensorSpec((1, 1, config.hidden)),
        "attention_mask": tir.TensorSpec((1, 1, 1, tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"velocity": tir.TensorSpec((1, tokens, config.out_channels))}
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    head = bindings.stage(
        WindowOutput(config, gcd(tokens, 512), residual_scale=residual_scale, bits=bits), prefix="final_layer.image"
    )
    velocity = graph.buffer(outputs["velocity"], name="velocity")
    window = gcd(tokens, 512)
    with graph.loop(1) as layer:
        with graph.loop(graph.input("active_tokens"), capacity=tokens // window, tile=window) as index:
            graph.call(
                head,
                graph.view(graph.input("hidden_states"), (1, window, config.hidden), axis=1, index=index),
                graph.input("time_vector"),
                graph.view(graph.input("attention_mask"), (1, 1, 1, window), axis=3, index=index),
                outputs=(graph.view(velocity, (1, window, config.out_channels), axis=1, index=index),),
                layer=layer,
            )
    return bindings.finish(
        f"transformer_output_dynamic_{tokens}",
        "transformer_output",
        graph.build({"velocity": velocity}),
        inputs,
        outputs,
    )
