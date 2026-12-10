"""Dynamic active-prefix SenseNova MoT image_llm_core / denoiser with windowed QKV/FFN."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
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
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import CopyHidden, copy_windowed_prefix

from .model import (
    CachePorts,
    SenseNovaDenoiserHead,
    SenseNovaImageCoreHead,
    SenseNovaMLP,
    SenseNovaModelConfig,
    _split_head_bindings,
    cache_ports,
)


class _ScalarEmbedderMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, *, bits: int) -> None:
        self.fc1 = nn.Linear(in_dim, hidden_size, bits=bits, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "fc1.weight": CheckpointBinding("0.weight"),
                "fc1.bias": CheckpointBinding("0.bias"),
                "fc2.weight": CheckpointBinding("2.weight"),
                "fc2.bias": CheckpointBinding("2.bias"),
            }
        )

    def forward(self, scalar_embeds: Tensor) -> Tensor:
        return self.fc2(silu(self.fc1(scalar_embeds)))


class _ScalarEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, *, bits: int) -> None:
        self.mlp = _ScalarEmbedderMLP(in_dim, hidden_size, bits=bits)

    def forward(self, scalar_embeds: Tensor) -> Tensor:
        return self.mlp(scalar_embeds)


class SenseNovaCondEmbed(nn.Model):
    """Compute timestep + noise_scale conditioning vector once per step."""

    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.timestep_embedder = _ScalarEmbedder(config.frequency_embedding_size, config.hidden_size, bits=bits)
        self.noise_scale_embedder = _ScalarEmbedder(config.frequency_embedding_size, config.hidden_size, bits=bits)

    def forward(self, timestep_embeds: Tensor, noise_scale_embeds: Tensor) -> Tensor:
        t_emb = reshape(self.timestep_embedder(timestep_embeds), (1, 1, self.hidden_size))
        n_emb = reshape(self.noise_scale_embedder(noise_scale_embeds), (1, 1, self.hidden_size))
        return add(t_emb, n_emb)


class SenseNovaWindowAddCond(nn.Model):
    def forward(self, image_embeds: Tensor, cond: Tensor) -> Tensor:
        return add(image_embeds, cond)


class _MotGenWindowSelfAttnQKV(nn.Module):
    def __init__(self, config: SenseNovaModelConfig, *, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.branch_dim = config.head_dim // 2

        self.q_proj_t_mot_gen = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.q_proj_hw_mot_gen = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_t_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_hw_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.v_proj_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.q_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.q_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.rope = RoPE()
        self._configure_bindings(config.hidden_size)

    def _configure_bindings(self, hidden_size: int) -> None:
        bindings: dict[str, CheckpointBinding] = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj_mot_gen",
                source_norm_hw="q_norm_hw_mot_gen",
                target_t="q_proj_t_mot_gen",
                target_hw="q_proj_hw_mot_gen",
                target_norm_hw="q_norm_hw_mot_gen",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=hidden_size,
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
                hidden_size=hidden_size,
            )
        )
        self.set_checkpoint_bindings(bindings)

    def forward(self, normed: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s, h, kvh, hd, bd = self.window, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        q_t = transpose(self.q_norm_mot_gen(reshape(self.q_proj_t_mot_gen(normed), (1, s, h, bd))), (0, 2, 1, 3))
        q_hw = transpose(self.q_norm_hw_mot_gen(reshape(self.q_proj_hw_mot_gen(normed), (1, s, h, bd))), (0, 2, 1, 3))
        k_t = transpose(self.k_norm_mot_gen(reshape(self.k_proj_t_mot_gen(normed), (1, s, kvh, bd))), (0, 2, 1, 3))
        k_hw = transpose(
            self.k_norm_hw_mot_gen(reshape(self.k_proj_hw_mot_gen(normed), (1, s, kvh, bd))), (0, 2, 1, 3)
        )
        v = transpose(reshape(self.v_proj_mot_gen(normed), (1, s, kvh, hd)), (0, 2, 1, 3))

        q_packed = reshape(concat((q_t, q_hw), dim=-1), (1, h, 2 * s, bd))
        k_packed = reshape(concat((k_t, k_hw), dim=-1), (1, kvh, 2 * s, bd))
        q_rotated = reshape(self.rope(q_packed, rope_cos, rope_sin), (1, h, s, hd))
        q = reshape(transpose(q_rotated, (0, 2, 1, 3)), (1, s, h * hd))
        k = reshape(self.rope(k_packed, rope_cos, rope_sin), (1, kvh, s, hd))
        return q, k, v


class SenseNovaMotGenWindowQKV(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, window: int, bits: int) -> None:
        self.input_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _MotGenWindowSelfAttnQKV(config, window=window, bits=bits)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.self_attn(self.input_layernorm_mot_gen(hidden), rope_cos, rope_sin)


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


class _MotGenWindowOutAttention(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, *, bits: int) -> None:
        self.o_proj_mot_gen = nn.Linear(in_dim, hidden_size, bits=bits, bias=False)

    def forward(self, context: Tensor) -> Tensor:
        return self.o_proj_mot_gen(context)


class SenseNovaMotGenWindowPost(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, window: int, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.self_attn = _MotGenWindowOutAttention(
            self.heads * self.head_dim, config.hidden_size, bits=attention_bits
        )
        self.post_attention_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp_mot_gen = SenseNovaMLP(config, bits=ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(context))
        mlp_out = self.mlp_mot_gen(self.post_attention_layernorm_mot_gen(hidden))
        return add(hidden, mlp_out)


def compose_dynamic_image_llm(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: SenseNovaModelConfig,
    *,
    image_embeds: tir.TensorHandle,
    timestep_embeds: tir.TensorHandle,
    noise_scale_embeds: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    output_spec: tir.TensorSpec,
    image_token_capacity: int,
    cache_capacity: int,
    window: int,
    export_core: bool,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
) -> tir.TensorHandle:
    """Wire the windowed dynamic-token SenseNova MoT schedule over explicit workspace buffers."""
    width = config.hidden_size
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    branch_dim = head_dim // 2
    out_dim = config.hidden_size if export_core else config.output_patch_dim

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

    ports = cache_ports(config, cache_capacity)
    qkv_stage = builder.stage(
        SenseNovaMotGenWindowQKV(config, window=window, bits=attention_bits),
        "language_model.model.layers",
        indices=range(config.num_hidden_layers),
    )
    prep_q_stage = builder.stage(SenseNovaMotGenWindowPrepQ(config, window=window))
    attn_stage = builder.stage(
        SenseNovaMotGenWindowCachedAttention(config, window=window),
        layer_ports=ports,
        native_io=True,
    )
    post_stage = builder.stage(
        SenseNovaMotGenWindowPost(config, window=window, attention_bits=attention_bits, ffn_bits=ffn_bits),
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

    out_buf = graph.buffer(output_spec, name="image_output")
    head_stage = (
        builder.stage(SenseNovaImageCoreHead(config))
        if export_core
        else builder.stage(SenseNovaDenoiserHead(config, bits=bits), "fm_modules")
    )
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=image_token_capacity // window, tile=window) as w_idx:
            graph.call(
                head_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                outputs=(graph.view(out_buf, (1, window, out_dim), axis=1, index=w_idx),),
                layer=layer,
            )

    return out_buf
