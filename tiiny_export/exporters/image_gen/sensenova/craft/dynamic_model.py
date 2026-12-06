"""Dynamic active-prefix SenseNova MoT image_llm_core / denoiser with windowed QKV/FFN."""

from __future__ import annotations

from dataclasses import replace
from math import gcd

import tiiny_ir as tir

from tiiny_craft import (
    FlashAttention,
    KVCache,
    RoPE,
    Tensor,
    add,
    concat,
    nn,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft.schedule import CopyHidden, copy_windowed_prefix
from tiiny_export.exporters.image_gen.sensenova.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.image_gen.sensenova.craft.model import (
    CachePorts,
    SenseNovaDenoiserHead,
    SenseNovaImageCoreHead,
    SenseNovaMLP,
    SenseNovaModelConfig,
    _split_head_bindings,
)


class SenseNovaCondEmbed(nn.Model):
    """Compute timestep + noise_scale conditioning vector once per step."""

    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.timestep_embedder = nn.Module()
        self.timestep_embedder.mlp = nn.Module()
        setattr(
            self.timestep_embedder.mlp,
            "0",
            nn.Linear(config.frequency_embedding_size, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.timestep_embedder.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )
        self.noise_scale_embedder = nn.Module()
        self.noise_scale_embedder.mlp = nn.Module()
        setattr(
            self.noise_scale_embedder.mlp,
            "0",
            nn.Linear(config.frequency_embedding_size, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.noise_scale_embedder.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )

    def forward(self, timestep_embeds: Tensor, noise_scale_embeds: Tensor) -> Tensor:
        t0 = getattr(self.timestep_embedder.mlp, "0")
        t2 = getattr(self.timestep_embedder.mlp, "2")
        n0 = getattr(self.noise_scale_embedder.mlp, "0")
        n2 = getattr(self.noise_scale_embedder.mlp, "2")
        t_emb = reshape(t2(silu(t0(timestep_embeds))), (1, 1, self.hidden_size))
        n_emb = reshape(n2(silu(n0(noise_scale_embeds))), (1, 1, self.hidden_size))
        return add(t_emb, n_emb)


class SenseNovaWindowAddCond(nn.Model):
    def forward(self, image_embeds: Tensor, cond: Tensor) -> Tensor:
        return add(image_embeds, cond)


class SenseNovaMotGenWindowQKV(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.branch_dim = config.head_dim // 2

        self.input_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj_t_mot_gen = nn.Linear(
            config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False
        )
        self.self_attn.q_proj_hw_mot_gen = nn.Linear(
            config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False
        )
        self.self_attn.k_proj_t_mot_gen = nn.Linear(
            config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False
        )
        self.self_attn.k_proj_hw_mot_gen = nn.Linear(
            config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False
        )
        self.self_attn.v_proj_mot_gen = nn.Linear(
            config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False
        )
        self.self_attn.q_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.self_attn.q_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)

        bindings = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj_mot_gen",
                source_norm_hw="q_norm_hw_mot_gen",
                target_t="q_proj_t_mot_gen",
                target_hw="q_proj_hw_mot_gen",
                target_norm_hw="q_norm_hw_mot_gen",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        bindings.update(
            _split_head_bindings(
                source_proj="k_proj_mot_gen",
                source_norm_hw="k_norm_hw_mot_gen",
                target_t="k_proj_t_mot_gen",
                target_hw="k_proj_hw_mot_gen",
                target_norm_hw="k_norm_hw_mot_gen",
                num_heads=self.kv_heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        self.self_attn.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s, h, kvh, hd, bd = self.window, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        normed = self.input_layernorm_mot_gen(hidden)
        q_t = transpose(
            self.self_attn.q_norm_mot_gen(reshape(self.self_attn.q_proj_t_mot_gen(normed), (1, s, h, bd))), (0, 2, 1, 3)
        )
        q_hw = transpose(
            self.self_attn.q_norm_hw_mot_gen(reshape(self.self_attn.q_proj_hw_mot_gen(normed), (1, s, h, bd))),
            (0, 2, 1, 3),
        )
        k_t = transpose(
            self.self_attn.k_norm_mot_gen(reshape(self.self_attn.k_proj_t_mot_gen(normed), (1, s, kvh, bd))),
            (0, 2, 1, 3),
        )
        k_hw = transpose(
            self.self_attn.k_norm_hw_mot_gen(reshape(self.self_attn.k_proj_hw_mot_gen(normed), (1, s, kvh, bd))),
            (0, 2, 1, 3),
        )
        v = transpose(reshape(self.self_attn.v_proj_mot_gen(normed), (1, s, kvh, hd)), (0, 2, 1, 3))

        rope = RoPE()
        q_packed = reshape(concat((q_t, q_hw), dim=-1), (1, h, 2 * s, bd))
        k_packed = reshape(concat((k_t, k_hw), dim=-1), (1, kvh, 2 * s, bd))
        q = reshape(transpose(reshape(rope(q_packed, rope_cos, rope_sin), (1, h, s, hd)), (0, 2, 1, 3)), (1, s, h * hd))
        k = reshape(rope(k_packed, rope_cos, rope_sin), (1, kvh, s, hd))
        return q, k, v


class SenseNovaMotGenWindowPrepQ(nn.Model):
    """Unpack one active Q window into 4D [1, H, window, D] for windowed cached GQA attention."""

    def __init__(self, config: SenseNovaModelConfig, *, window: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim

    def forward(self, query_flat: Tensor) -> Tensor:
        return transpose(reshape(query_flat, (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))


class SenseNovaMotGenWindowCachedAttention(nn.Model):
    """Windowed-Q read-only prefix KV-cache + GQA attention matching text_prefill/condition_prefill cache ABI."""

    def __init__(self, config: SenseNovaModelConfig, *, window: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.kv_cache = KVCache(axis=2, need_align=True, write_back=False)
        self.attention = FlashAttention(
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            is_causal=False,
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        k_full = self.kv_cache(key, ports.key, valid_length=past_seq_length, current_length=current_input_length)
        v_full = self.kv_cache(value, ports.value, valid_length=past_seq_length, current_length=current_input_length)
        ctx = self.attention(query, k_full, v_full, mask=attention_mask)
        return reshape(transpose(ctx, (0, 2, 1, 3)), (1, self.window, self.heads * self.head_dim))


class SenseNovaMotGenWindowPost(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, window: int, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.self_attn = nn.Module()
        self.self_attn.o_proj_mot_gen = nn.Linear(
            self.heads * self.head_dim, config.hidden_size, bits=attention_bits, bias=False
        )
        self.post_attention_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp_mot_gen = SenseNovaMLP(config, bits=ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        attn_out = self.self_attn.o_proj_mot_gen(context)
        hidden = add(hidden, attn_out)
        return add(hidden, self.mlp_mot_gen(self.post_attention_layernorm_mot_gen(hidden)))


def build_dynamic_image_llm(
    config: SenseNovaModelConfig,
    *,
    component: str,
    image_token_capacity: int = 4608,
    cache_capacity: int = 12288,
    export_core: bool = True,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    window: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic SenseNova image_llm_core / denoiser with windowed QKV/FFN."""
    if image_token_capacity <= 0 or image_token_capacity % 64 or cache_capacity <= 0:
        raise ValueError("dynamic SenseNova requires 64-aligned image_token_capacity and positive cache_capacity")
    if window is None:
        window = gcd(image_token_capacity, 512)
    elif window <= 0 or window % 64 or image_token_capacity % window:
        raise ValueError("window must be positive, 64-aligned, and divide image_token_capacity")
    total_width = cache_capacity + image_token_capacity
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width = config.hidden_size
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    branch_dim = head_dim // 2

    out_name = "hidden_states" if export_core else "x_pred"
    out_dim = config.hidden_size if export_core else config.output_patch_dim

    inputs = {
        "image_embeds": tir.TensorSpec((1, image_token_capacity, width)),
        "timestep_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "noise_scale_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "rope_cos": tir.TensorSpec((1, 1, 2 * image_token_capacity, branch_dim)),
        "rope_sin": tir.TensorSpec((1, 1, 2 * image_token_capacity, branch_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_width)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {out_name: tir.TensorSpec((1, image_token_capacity, out_dim))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    (
        image_embeds,
        timestep_embeds,
        noise_scale_embeds,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        active_tokens,
    ) = graph.inputs

    cond = graph.call(
        builder.stage(SenseNovaCondEmbed(config, bits=bits), "fm_modules"),
        timestep_embeds,
        noise_scale_embeds,
        outputs=1,
    )

    state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="residual_workspace")
    q_dim = heads * head_dim
    query_buf = graph.buffer(tir.TensorSpec((1, image_token_capacity, q_dim)), name="query")
    key_buf = graph.buffer(tir.TensorSpec((1, kv_heads, image_token_capacity, head_dim)), name="key", native=True)
    value_buf = graph.buffer(tir.TensorSpec((1, kv_heads, image_token_capacity, head_dim)), name="value", native=True)
    q_tile = graph.buffer(tir.TensorSpec((1, heads, window, head_dim)), name="query_tile")

    add_cond_stage = builder.stage(SenseNovaWindowAddCond())
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                add_cond_stage,
                graph.view(image_embeds, (1, window, width), axis=1, index=w_idx),
                cond,
                outputs=(graph.view(state, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    cache_spec = tir.TensorSpec((1, kv_heads, cache_capacity, head_dim))
    cache_ports = CachePorts(cache_spec, cache_spec)
    qkv_stage = builder.stage(
        SenseNovaMotGenWindowQKV(config, window=window, bits=attn_bits),
        "language_model.model.layers",
        indices=range(config.num_hidden_layers),
    )
    prep_q_stage = builder.stage(SenseNovaMotGenWindowPrepQ(config, window=window))
    attn_stage = replace(
        builder.stage(
            SenseNovaMotGenWindowCachedAttention(config, window=window),
            layer_ports=cache_ports,
        ),
        codegen_backend="cpp-v2",
        native_io=True,
    )
    post_stage = builder.stage(
        SenseNovaMotGenWindowPost(config, window=window, attention_bits=attn_bits, ffn_bits=mlp_bits),
        "language_model.model.layers",
        indices=range(config.num_hidden_layers),
    )
    copy_stage = builder.stage(CopyHidden())

    with graph.loop(config.num_hidden_layers) as layer:
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                graph.view(rope_cos, (1, 1, 2 * window, branch_dim), axis=2, index=w_idx),
                graph.view(rope_sin, (1, 1, 2 * window, branch_dim), axis=2, index=w_idx),
                outputs=(
                    graph.view(query_buf, (1, window, q_dim), axis=1, index=w_idx),
                    graph.view(key_buf, (1, kv_heads, window, head_dim), axis=2, index=w_idx),
                    graph.view(value_buf, (1, kv_heads, window, head_dim), axis=2, index=w_idx),
                ),
                layer=layer,
            )
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                prep_q_stage,
                graph.view(query_buf, (1, window, q_dim), axis=1, index=w_idx),
                outputs=(graph.view(q_tile, (1, heads, window, head_dim)),),
                layer=layer,
            )
            ctx_tile = graph.call(
                attn_stage,
                q_tile,
                key_buf,
                value_buf,
                attention_mask,
                past_seq_length,
                current_input_length,
                outputs=1,
                layer=layer,
            )
            graph.call(
                post_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                ctx_tile,
                outputs=(graph.view(residual, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )
        copy_windowed_prefix(
            graph,
            copy_stage,
            residual,
            state,
            active_tokens,
            capacity=image_token_capacity,
            window_size=window,
            window_shape=(1, window, width),
            axis=1,
        )

    out_buf = graph.buffer(outputs[out_name], name=out_name)
    head_stage = builder.stage(
        SenseNovaImageCoreHead(config) if export_core else SenseNovaDenoiserHead(config, bits=bits)
    )
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                head_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                outputs=(graph.view(out_buf, (1, window, out_dim), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"{component}_{image_token_capacity}_cacheconcat",
        component,
        graph.build({out_name: out_buf}),
        inputs,
        outputs,
    )
