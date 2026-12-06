"""Dynamic active-prefix transformer_target_image for Qwen-Image 2.1 with shared prefix KV-cache."""

from __future__ import annotations

from dataclasses import replace
from math import gcd

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    KVCache,
    RoPE,
    Tensor,
    add,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import (
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.common.craft.schedule import CopyHidden, copy_windowed_prefix

from .graph import GraphBuilder
from .transformer import (
    CachePorts,
    Conditioning,
    FeedForward,
    ImageInput,
    TransformerConfig,
    cache_ports,
)


class TargetWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.width = config.attention_head_dim
        self.hidden = config.hidden_size
        self.img_norm1 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.attn.to_k = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.attn.to_v = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.attn.norm_q = nn.RMSNorm(self.width, eps=1e-6)
        self.attn.norm_k = nn.RMSNorm(self.width, eps=1e-6)
        projection = interleaved_to_half_rotate_proj(self.heads, self.width, self.hidden)
        norm = interleaved_to_half_rotate_norm(self.width)
        self.attn.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", projection),
                "to_k.weight": CheckpointBinding("to_k.weight", projection),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm),
            }
        )

    def forward(
        self, hidden: Tensor, modulation: Tensor, cosine: Tensor, sine: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        scale1 = slice_tensor(modulation, -1, 0, self.hidden)
        normed = mul(self.img_norm1(hidden), add(scale1, 1))
        shape = (1, self.window, self.heads, self.width)
        flat = (1, self.window, self.hidden)
        q = reshape(RoPE()(self.attn.norm_q(reshape(self.attn.to_q(normed), shape)), cosine, sine), flat)
        k = transpose(RoPE()(self.attn.norm_k(reshape(self.attn.to_k(normed), shape)), cosine, sine), (0, 2, 1, 3))
        v = transpose(reshape(self.attn.to_v(normed), shape), (0, 2, 1, 3))
        return q, k, v


class TargetWindowPrepQ(nn.Model):
    """Unpack one active Q window into 4D [1, H, window, D] for windowed cached attention."""

    def __init__(self, config: TransformerConfig, window: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim

    def forward(self, query_flat: Tensor) -> Tensor:
        return transpose(reshape(query_flat, (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))


class TargetWindowCachedAttention(nn.Model):
    """Windowed-Q read-only prefix KV-cache + target attention preserving exact cross-graph cache ABI."""

    def __init__(self, config: TransformerConfig, *, window: int) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.hidden = config.hidden_size
        self.cache = KVCache(write_back=False)
        self.attention = FlashAttention(num_heads=config.num_attention_heads, is_causal=False)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        past: Tensor,
        current: Tensor,
        ports: CachePorts,
    ) -> Tensor:
        k_full = self.cache(key, ports.key, valid_length=past, current_length=current)
        v_full = self.cache(value, ports.value, valid_length=past, current_length=current)
        ctx = self.attention(query, k_full, v_full, mask=mask)
        return reshape(transpose(ctx, (0, 2, 1, 3)), (1, self.window, self.hidden))


class TargetWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.hidden = config.hidden_size
        self.attn = nn.Module()
        self.attn.to_out = nn.Linear(self.hidden, self.hidden, bits=attention_bits, bias=False)
        self.attn.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})
        self.img_norm2 = nn.LayerNorm(self.hidden, eps=config.eps, elementwise_affine=False)
        self.img_mlp = FeedForward(self.hidden, self.hidden * config.mlp_ratio, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor) -> Tensor:
        gate1 = slice_tensor(modulation, -1, self.hidden, 2 * self.hidden)
        scale2 = slice_tensor(modulation, -1, 2 * self.hidden, 3 * self.hidden)
        gate2 = slice_tensor(modulation, -1, 3 * self.hidden, 4 * self.hidden)
        attended = self.attn.to_out(context)
        hidden = add(hidden, mul(tanh(gate1), attended))
        return add(hidden, mul(tanh(gate2), self.img_mlp(mul(self.img_norm2(hidden), add(scale2, 1)))))


class TargetFinalMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm_out = nn.Module()
        self.norm_out.linear = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, conditioning: Tensor) -> Tensor:
        return self.norm_out.linear(silu(conditioning))


class TargetWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm_out = nn.Module()
        self.norm_out.norm = nn.LayerNorm(config.hidden_size, eps=config.eps, elementwise_affine=False)
        self.proj_out = nn.Linear(config.hidden_size, config.out_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, scale: Tensor) -> Tensor:
        return self.proj_out(mul(self.norm_out.norm(hidden), add(scale, 1)))


def build_dynamic_target(
    config: TransformerConfig,
    *,
    length: int = 16896,
    prefix_capacity: int = 17024,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
):
    """Build single-bucket dynamic Qwen-Image 2.1 target graph with windowed QKV/FFN."""
    if length < 1 or length % 64 or prefix_capacity < 1 or prefix_capacity % 64:
        raise ValueError("DiT bucket and prefix capacity must be positive and 64-aligned")
    window = gcd(length, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, head_dim = config.hidden_size, config.attention_head_dim

    inputs = {
        "latents": tir.TensorSpec((1, length, config.in_channels)),
        "timestep_frequency": tir.TensorSpec((2, 256)),
        "rope_cos": tir.TensorSpec((1, length, 1, head_dim)),
        "rope_sin": tir.TensorSpec((1, length, 1, head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, prefix_capacity + length)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"sample": tir.TensorSpec((1, length, config.out_channels))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        latents,
        timestep_frequency,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        active_tokens,
    ) = graph.inputs

    conditioning_state, modulation = graph.call(
        builder.stage(Conditioning(config, bits, row=0), "transformer"),
        timestep_frequency,
        outputs=2,
    )

    heads = config.num_attention_heads
    state = graph.buffer(tir.TensorSpec((1, length, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, length, width)), name="residual_workspace")
    query_buf = graph.buffer(tir.TensorSpec((1, length, width)), name="query")
    key_buf = graph.buffer(tir.TensorSpec((1, heads, length, head_dim)), name="key", native=True)
    value_buf = graph.buffer(tir.TensorSpec((1, heads, length, head_dim)), name="value", native=True)
    q_tile = graph.buffer(tir.TensorSpec((1, heads, window, head_dim)), name="query_tile")

    proj_stage = builder.stage(ImageInput(config, bits), "transformer")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=length // window, tile=window) as w_idx:
            graph.call(
                proj_stage,
                graph.view(latents, (1, window, config.in_channels), axis=1, index=w_idx),
                outputs=(graph.view(state, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    qkv_stage = builder.stage(
        TargetWindowQKV(config, window, attn_bits),
        "transformer.transformer_blocks",
        indices=range(config.num_layers),
    )
    prep_q_stage = builder.stage(TargetWindowPrepQ(config, window))
    attn_stage = replace(
        builder.stage(
            TargetWindowCachedAttention(config, window=window),
            layer_ports=cache_ports(config, prefix_capacity),
        ),
        codegen_backend="cpp-v2",
        native_io=True,
    )
    post_stage = builder.stage(
        TargetWindowPost(config, window, attention_bits=attn_bits, ffn_bits=mlp_bits),
        "transformer.transformer_blocks",
        indices=range(config.num_layers),
    )
    copy_stage = builder.stage(CopyHidden())

    with graph.loop(config.num_layers) as layer:
        with graph.loop(active_tokens, capacity=length // window, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                modulation,
                graph.view(rope_cos, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(rope_sin, (1, window, 1, head_dim), axis=1, index=w_idx),
                outputs=(
                    graph.view(query_buf, (1, window, width), axis=1, index=w_idx),
                    graph.view(key_buf, (1, heads, window, head_dim), axis=2, index=w_idx),
                    graph.view(value_buf, (1, heads, window, head_dim), axis=2, index=w_idx),
                ),
                layer=layer,
            )
        with graph.loop(active_tokens, capacity=length // window, tile=window) as w_idx:
            graph.call(
                prep_q_stage,
                graph.view(query_buf, (1, window, width), axis=1, index=w_idx),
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
                modulation,
                outputs=(graph.view(residual, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )
        copy_windowed_prefix(
            graph,
            copy_stage,
            residual,
            state,
            active_tokens,
            capacity=length,
            window_size=window,
            window_shape=(1, window, width),
            axis=1,
        )

    out_scale = graph.call(builder.stage(TargetFinalMod(config, bits), "transformer"), conditioning_state, outputs=1)
    sample_buf = graph.buffer(outputs["sample"], name="sample")
    out_stage = builder.stage(TargetWindowOutput(config, bits), "transformer")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=length // window, tile=window) as w_idx:
            graph.call(
                out_stage,
                graph.view(state, (1, window, width), axis=1, index=w_idx),
                out_scale,
                outputs=(graph.view(sample_buf, (1, window, config.out_channels), axis=1, index=w_idx),),
                layer=layer,
            )

    return builder.finish(
        f"transformer_target_image_{length}",
        "transformer_target_image",
        graph.build({"sample": sample_buf}),
        inputs,
        outputs,
    )
