"""SD3.5 MMDiT transformer Craft graph matching the verified ONNX port contract."""

from __future__ import annotations

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    LayerNorm,
    MaskedAdd,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    gelu,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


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
    def from_dict(cls, config: dict) -> TransformerConfig:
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


class SD35Entry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        d = config.hidden_size
        self.patch_embed = nn.Linear(config.patch_input_dim, d, bits=bits, bias=True)
        self.timestep_fc1 = nn.Linear(config.timestep_projection_dim, d, bits=bits, bias=True)
        self.timestep_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.text_fc1 = nn.Linear(config.pooled_projection_dim, d, bits=bits, bias=True)
        self.text_fc2 = nn.Linear(d, d, bits=bits, bias=True)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    "pos_embed.proj.weight",
                    transforms=(TensorTransform("reshape", (d, config.patch_input_dim)),),
                ),
                "patch_embed.bias": CheckpointBinding("pos_embed.proj.bias"),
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
        self,
        latent_patches: Tensor,
        prompt_embeds: Tensor,
        pooled_prompt_embeds: Tensor,
        timestep_proj: Tensor,
        position_embedding: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden = add(self.patch_embed(latent_patches), position_embedding)
        t_emb = self.timestep_fc2(silu(self.timestep_fc1(timestep_proj)))
        p_emb = self.text_fc2(silu(self.text_fc1(pooled_prompt_embeds)))
        temb = add(t_emb, p_emb)
        context = self.context_embedder(prompt_embeds)
        return hidden, context, temb


class SD35AdaLNZero(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.dim = dim
        self.linear = nn.Linear(dim, 6 * dim, bits=bits, bias=True)

    def forward(self, hidden: Tensor, temb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        d = self.dim
        mod = reshape(self.linear(silu(temb)), (1, 1, 6 * d))
        shift_msa = Slice(2, 0, d)(mod)
        scale_msa = add(Slice(2, d, 2 * d)(mod), 1.0)
        gate_msa = Slice(2, 2 * d, 3 * d)(mod)
        shift_mlp = Slice(2, 3 * d, 4 * d)(mod)
        scale_mlp = add(Slice(2, 4 * d, 5 * d)(mod), 1.0)
        gate_mlp = Slice(2, 5 * d, 6 * d)(mod)
        normed = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale_msa), shift_msa)
        return normed, gate_msa, shift_mlp, scale_mlp, gate_mlp


class SD35AdaLNContinuous(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.dim = dim
        self.linear = nn.Linear(dim, 2 * dim, bits=bits, bias=True)

    def forward(self, hidden: Tensor, temb: Tensor) -> Tensor:
        d = self.dim
        mod = reshape(self.linear(silu(temb)), (1, 1, 2 * d))
        scale = add(Slice(2, 0, d)(mod), 1.0)
        shift = Slice(2, d, 2 * d)(mod)
        return add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale), shift)


class SD35JointAttention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        image_tokens: int,
        text_tokens: int,
        bits: int,
        *,
        context_pre_only: bool,
    ) -> None:
        self.image_tokens = image_tokens
        self.text_tokens = text_tokens
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.context_pre_only = context_pre_only
        d = config.hidden_size
        hd = config.attention_head_dim

        self.to_q = nn.Linear(d, d, bits=bits, bias=True)
        self.to_k = nn.Linear(d, d, bits=bits, bias=True)
        self.to_v = nn.Linear(d, d, bits=bits, bias=True)
        self.norm_q = nn.RMSNorm(hd, eps=1e-6)
        self.norm_k = nn.RMSNorm(hd, eps=1e-6)
        if not context_pre_only:
            self.add_q_proj = nn.Linear(d, d, bits=bits, bias=True)
            self.norm_added_q = nn.RMSNorm(hd, eps=1e-6)
        self.add_k_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.add_v_proj = nn.Linear(d, d, bits=bits, bias=True)
        self.norm_added_k = nn.RMSNorm(hd, eps=1e-6)
        self.to_out = nn.Linear(d, d, bits=bits, bias=True)
        if not context_pre_only:
            self.to_add_out = nn.Linear(d, d, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "to_out.bias": CheckpointBinding("to_out.0.bias"),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        img, txt, h, hd, d = self.image_tokens, self.text_tokens, self.heads, self.head_dim, self.hidden_size
        total = img + txt

        q = self.norm_q(transpose(reshape(self.to_q(hidden), (1, img, h, hd)), (0, 2, 1, 3)))
        k = self.norm_k(transpose(reshape(self.to_k(hidden), (1, img, h, hd)), (0, 2, 1, 3)))
        v = transpose(reshape(self.to_v(hidden), (1, img, h, hd)), (0, 2, 1, 3))

        ck = self.norm_added_k(transpose(reshape(self.add_k_proj(context), (1, txt, h, hd)), (0, 2, 1, 3)))
        cv = transpose(reshape(self.add_v_proj(context), (1, txt, h, hd)), (0, 2, 1, 3))

        key = transpose(concat((k, ck), dim=2), (0, 1, 3, 2))
        value = concat((v, cv), dim=2)
        pv_prec = HMFP(8, 8) if total % 64 == 0 else None

        if self.context_pre_only:
            # Final block discards text outputs, so skip unused text queries to avoid dead parameter slots.
            query = mul(q, hd**-0.5)
            scores = MaskedAdd()(matmul(query, key, precision=HMFP(8, 8)), attention_mask)
            probs = softmax(scores, dim=-1)
            attended = matmul(probs, value, precision=pv_prec)
            image_out = self.to_out(reshape(transpose(attended, (0, 2, 1, 3)), (1, img, d)))
            return image_out, None

        cq = self.norm_added_q(transpose(reshape(self.add_q_proj(context), (1, txt, h, hd)), (0, 2, 1, 3)))
        query = mul(concat((q, cq), dim=2), hd**-0.5)
        scores = MaskedAdd()(matmul(query, key, precision=HMFP(8, 8)), attention_mask)
        probs = softmax(scores, dim=-1)
        attended = matmul(probs, value, precision=pv_prec)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, total, d))

        image_out = self.to_out(Slice(1, 0, img)(merged))
        context_out = self.to_add_out(Slice(1, img, total)(merged))
        return image_out, context_out


class SD35FeedForward(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.proj = nn.Linear(dim, 4 * dim, bits=bits, bias=True)
        self.out = nn.Linear(4 * dim, dim, bits=bits, bias=True)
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


class SD35JointBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        image_tokens: int,
        text_tokens: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        d = config.hidden_size
        attn_b = bits if attention_bits is None else attention_bits
        ffn_b = bits if ffn_bits is None else ffn_bits
        self.dim = d
        self.norm1 = SD35AdaLNZero(d, bits)
        self.norm1_context = SD35AdaLNZero(d, bits)
        self.attn = SD35JointAttention(config, image_tokens, text_tokens, attn_b, context_pre_only=False)
        self.ff = SD35FeedForward(d, ffn_b)
        self.ff_context = SD35FeedForward(d, ffn_b)

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        temb: Tensor,
        attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        d = self.dim
        norm_h, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden, temb)
        norm_c, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(context, temb)

        attn_h, attn_c = self.attn(norm_h, norm_c, attention_mask)
        assert attn_c is not None
        hidden = add(hidden, mul(gate_msa, attn_h))
        norm_h2 = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale_mlp), shift_mlp)
        hidden = add(hidden, mul(gate_mlp, self.ff(norm_h2)))

        context = add(context, mul(c_gate_msa, attn_c))
        norm_c2 = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(context), c_scale_mlp), c_shift_mlp)
        context = add(context, mul(c_gate_mlp, self.ff_context(norm_c2)))
        return hidden, context


class SD35LastJointBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        image_tokens: int,
        text_tokens: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        d = config.hidden_size
        attn_b = bits if attention_bits is None else attention_bits
        ffn_b = bits if ffn_bits is None else ffn_bits
        self.dim = d
        self.norm1 = SD35AdaLNZero(d, bits)
        self.norm1_context = SD35AdaLNContinuous(d, bits)
        self.attn = SD35JointAttention(config, image_tokens, text_tokens, attn_b, context_pre_only=True)
        self.ff = SD35FeedForward(d, ffn_b)

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        temb: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        d = self.dim
        norm_h, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden, temb)
        norm_c = self.norm1_context(context, temb)
        attn_h, _ = self.attn(norm_h, norm_c, attention_mask)
        hidden = add(hidden, mul(gate_msa, attn_h))
        norm_h2 = add(mul(LayerNorm(d, eps=1e-6, force_fp32=True)(hidden), scale_mlp), shift_mlp)
        return add(hidden, mul(gate_mlp, self.ff(norm_h2)))


class SD35FinalHead(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm_out = SD35AdaLNContinuous(config.hidden_size, bits)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_output_dim, bits=bits, bias=True)

    def forward(self, hidden: Tensor, temb: Tensor) -> Tensor:
        return self.proj_out(self.norm_out(hidden, temb))


def build_transformer(
    config: TransformerConfig,
    *,
    width: int,
    height: int,
    text_sequence_length: int = 333,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("SD3.5 image width and height must be positive multiples of 16")
    image_tokens = (width // 16) * (height // 16)
    total_tokens = image_tokens + text_sequence_length

    builder = GraphBuilder(bits)
    entry = builder.stage(SD35Entry(config, bits))
    main_blocks = builder.stage(
        SD35JointBlock(
            config,
            image_tokens,
            text_sequence_length,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "transformer_blocks",
        indices=range(config.num_layers - 1),
    )
    last_block = builder.stage(
        SD35LastJointBlock(
            config,
            image_tokens,
            text_sequence_length,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "transformer_blocks",
        indices=(config.num_layers - 1,),
    )
    head = builder.stage(SD35FinalHead(config, bits))

    inputs = {
        "latent_patches": tir.TensorSpec((1, image_tokens, config.patch_input_dim)),
        "prompt_embeds": tir.TensorSpec((1, text_sequence_length, config.joint_attention_dim)),
        "pooled_prompt_embeds": tir.TensorSpec((1, config.pooled_projection_dim)),
        "timestep_proj": tir.TensorSpec((1, config.timestep_projection_dim)),
        "position_embedding": tir.TensorSpec((1, image_tokens, config.hidden_size)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
    }
    graph = tir.GraphBuilder(inputs)
    latent_patches, prompt_embeds, pooled_prompt_embeds, timestep_proj, position_embedding, attention_mask = (
        graph.inputs
    )
    hidden, context, temb = graph.call(
        entry,
        latent_patches,
        prompt_embeds,
        pooled_prompt_embeds,
        timestep_proj,
        position_embedding,
        outputs=3,
    )
    with graph.loop(config.num_layers - 1):
        hidden, context = graph.call(main_blocks, hidden, context, temb, attention_mask, outputs=(hidden, context))
    hidden = graph.call(last_block, hidden, context, temb, attention_mask, outputs=(hidden,))
    out = graph.call(head, hidden, temb, outputs=1)
    program = graph.build({"noise_prediction_patches": out})

    return builder.finish(
        f"transformer_{width}x{height}_text{text_sequence_length}",
        "transformer",
        program,
        inputs,
        {"noise_prediction_patches": tir.TensorSpec((1, image_tokens, config.patch_output_dim))},
    )
