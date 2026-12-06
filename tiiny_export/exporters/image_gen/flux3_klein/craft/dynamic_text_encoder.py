"""Layer-major chunked text prefill preserving Flux3's masked 80-token padding rows."""

from dataclasses import replace
from math import gcd

import tiiny_ir as tir

from tiiny_craft import (
    FlashAttention,
    RoPE,
    Tensor,
    add,
    arange,
    full,
    less,
    nn,
    reshape,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import (
    CopyHidden,
    append_ping_pong_layers,
    chunked_prefill_cursors,
    copy_windowed_prefix,
)
from tiiny_export.exporters.image_gen.flux3_klein.craft.text_encoder import (
    Flux3TextAttention,
    Flux3TextLayer,
    Flux3TextTapAccumulate,
    Flux3TextTapFirst,
    TextConfig,
)
from tiiny_export.exporters.image_gen.flux3_klein.specs import RESIDUAL_SCALE


class ChunkedAttention(Flux3TextAttention):
    def __init__(self, config, length, bits):
        super().__init__(config, length, bits)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        # Padding queries are retained but padding keys stay masked. Pure causal
        # attention cannot represent this policy; masked static GQA uses FP16 KV.
        self.flash = FlashAttention(self.heads, num_kv_heads=self.kv_heads, is_causal=False)

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past: Tensor,
        current: Tensor,
    ) -> Tensor:
        q = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        k = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        cosine, sine = transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3))
        q = transpose(RoPE()(q, cosine, sine), (0, 2, 1, 3))
        k = transpose(RoPE()(k, cosine, sine), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        k = self.cache(k, key_cache, valid_length=past, current_length=current)
        v = self.cache(v, value_cache, valid_length=past, current_length=current)
        context = self.flash(q, k, v, past_seq_length=past, current_input_length=current, mask=mask)
        keep = reshape(less(arange(self.length, dtype="int32"), current), (1, 1, self.length, 1))
        context = where(keep, context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        return self.o_proj(reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class ChunkedLayer(Flux3TextLayer):
    def __init__(self, config, length, bits, *, attention_bits=None, ffn_bits=None):
        super().__init__(config, length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
        self.self_attn = ChunkedAttention(config, length, bits if attention_bits is None else attention_bits)

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past: Tensor,
        current: Tensor,
    ) -> Tensor:
        keep = reshape(less(arange(self.self_attn.length, dtype="int32"), current), (1, self.self_attn.length, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        hidden = add(
            hidden,
            self.self_attn(self.input_layernorm(hidden), cosine, sine, mask, key_cache, value_cache, past, current),
        )
        result = add(hidden, self.mlp(self.post_attention_layernorm(hidden)))
        return where(keep, result, full((1, 1, 1), 1.0, dtype="float16"))


def build_dynamic_text_encoder(
    config: TextConfig,
    *,
    sequence_length=1024,
    residual_scale=RESIDUAL_SCALE,
    bits=8,
    attention_bits=None,
    ffn_bits=None,
):
    window = gcd(sequence_length, 512)
    if type(sequence_length) is not int or sequence_length <= 0 or sequence_length % 64 or residual_scale <= 0:
        raise ValueError("text capacity must be positive, 64-aligned and divisible by the prefill window")
    width, dim = config.hidden_size, config.head_dim
    hidden_spec = tir.TensorSpec((1, sequence_length, width))
    cache_spec = tir.TensorSpec((1, config.num_key_value_heads, sequence_length, dim))
    inputs = {
        "input_embeds": hidden_spec,
        **{name: tir.TensorSpec((1, 1, sequence_length, dim)) for name in ("rope_cos", "rope_sin")},
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, sequence_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "key_cache": cache_spec,
        "value_cache": cache_spec,
    }
    outputs = {"projected_text": tir.TensorSpec((1, sequence_length, config.projected_dim))}
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    active = graph.input("active_tokens")
    state = graph.buffer(hidden_spec, name="text_state")
    residual = graph.buffer(hidden_spec, name="text_residual")
    projected = graph.buffer(outputs["projected_text"], name="projected_text")
    projected_other = graph.buffer(outputs["projected_text"], name="projected_text_other")
    copy_windowed_prefix(
        graph,
        bindings.stage(CopyHidden()),
        graph.input("input_embeds"),
        state,
        active,
        capacity=sequence_length,
        window_size=window,
        window_shape=(1, window, width),
    )
    reset, count, advance = chunked_prefill_cursors(window)

    def emit(source, target, indices, layer):
        model = ChunkedLayer(config, window, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
        stage = replace(
            bindings.stage(model, prefix="model.language_model.layers", indices=indices), codegen_backend="cpp-v2"
        )
        offset = graph.call(reset, active)
        with graph.loop(active, capacity=sequence_length // window, tile=window) as index:
            current = graph.call(count, active, offset)
            graph.call(
                stage,
                graph.view(source, (1, window, width), axis=1, index=index),
                *(
                    graph.view(graph.input(name), (1, 1, window, dim), axis=2, index=index)
                    for name in ("rope_cos", "rope_sin")
                ),
                graph.view(graph.input("attention_mask"), (1, 1, window, sequence_length), axis=2, index=index),
                graph.input("key_cache"),
                graph.input("value_cache"),
                offset,
                current,
                outputs=(graph.view(target, (1, window, width), axis=1, index=index),),
                layer=layer,
            )
            graph.call(advance, offset, outputs=(offset,))

    start = 0
    for tap, stop in enumerate(config.output_layers):
        hidden = append_ping_pong_layers(graph, (start, stop), state, residual, emit)
        cls = Flux3TextTapFirst if tap == 0 else Flux3TextTapAccumulate
        stage = bindings.stage(
            cls(width, config.projected_dim, tap_index=tap, residual_scale=residual_scale, bits=bits)
        )
        destination = projected_other if tap else projected
        with graph.loop(1) as layer:
            with graph.loop(active, capacity=sequence_length // window, tile=window) as index:
                args = (graph.view(hidden, (1, window, width), axis=1, index=index),)
                target = graph.view(destination, (1, window, config.projected_dim), axis=1, index=index)
                if tap:
                    args += (graph.view(projected, (1, window, config.projected_dim), axis=1, index=index),)
                graph.call(stage, *args, outputs=(target,), layer=layer)
        if tap:
            projected, projected_other = projected_other, projected
        if hidden is residual:
            state, residual = residual, state
        start = stop
    return bindings.finish(
        f"text_encoder_chunked_{sequence_length}",
        "text_encoder",
        graph.build({"projected_text": projected}),
        inputs,
        outputs,
    )
