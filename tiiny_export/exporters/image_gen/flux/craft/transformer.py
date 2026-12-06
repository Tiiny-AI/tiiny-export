"""Flux.2 Transformer2DModel (dual-stream + single-stream DiT) with 4-axis RoPE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    Gather,
    MaskedAdd,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)


@dataclass(frozen=True)
class TransformerConfig:
    attention_head_dim: int = 128
    num_attention_heads: int = 24
    num_layers: int = 5
    num_single_layers: int = 20
    in_channels: int = 128
    out_channels: int = 128
    joint_attention_dim: int = 7680
    timestep_guidance_channels: int = 256
    mlp_ratio: float = 3.0
    axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32)
    rope_theta: float = 2000.0
    eps: float = 1e-6

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def mlp_hidden_dim(self) -> int:
        return int(self.inner_dim * self.mlp_ratio)

    @classmethod
    def from_dict(cls, config: dict) -> TransformerConfig:
        if config.get("patch_size", 1) != 1:
            raise ValueError("Flux.2 Craft requires patch_size=1")
        if config.get("guidance_embeds", False):
            raise ValueError("Flux.2 Klein Craft does not use guidance_embeds")
        values = {
            name: config[name] for name in cls.__dataclass_fields__ if name in config and config[name] is not None
        }
        if "axes_dims_rope" in values:
            values["axes_dims_rope"] = tuple(int(v) for v in values["axes_dims_rope"])
        if "out_channels" not in values:
            values["out_channels"] = int(values.get("in_channels", cls.in_channels))
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.attention_head_dim, self.num_attention_heads, self.num_layers, self.num_single_layers) <= 0:
            raise ValueError("Flux.2 transformer dimensions and layer counts must be positive")
        if self.attention_head_dim % 64:
            raise ValueError("Flux.2 attention_head_dim must be divisible by 64")
        if len(self.axes_dims_rope) != 4 or sum(self.axes_dims_rope) != self.attention_head_dim:
            raise ValueError("Flux.2 RoPE requires four axes summing to attention_head_dim")
        if any(width <= 0 or width % 2 for width in self.axes_dims_rope):
            raise ValueError("Flux.2 RoPE axis widths must be positive even integers")
        if self.mlp_hidden_dim % 64 or self.inner_dim % 64:
            raise ValueError("Flux.2 inner_dim and mlp_hidden_dim must be divisible by 64")


@dataclass(frozen=True)
class AxisRopeTable:
    length: int
    width: int
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inverse = 1.0 / (self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32, device="cpu") / self.width))
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32, device="cpu"), inverse)
        values = angles.sin() if self.sine else angles.cos()
        return torch.cat((values, values), dim=-1).half().numpy()


@dataclass(frozen=True)
class TextRopeConstant:
    length: int
    axes_dims: tuple[int, ...]
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        # Text ids are (0, 0, 0, 0..length-1): axes 0..2 have angle 0 (cos=1, sin=0), axis 3 varies with position.
        parts = []
        for axis_idx, width in enumerate(self.axes_dims):
            half = width // 2
            if axis_idx < 3:
                values = torch.zeros((self.length, half), dtype=torch.float32) if self.sine else torch.ones(
                    (self.length, half), dtype=torch.float32
                )
            else:
                inverse = 1.0 / (self.theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
                angles = torch.outer(torch.arange(self.length, dtype=torch.float32), inverse)
                values = angles.sin() if self.sine else angles.cos()
            parts.append(values)
        half_all = torch.cat(parts, dim=-1)
        return torch.cat((half_all, half_all), dim=-1).half().numpy().reshape(1, self.length, sum(self.axes_dims))


class FluxFeedForward(nn.Module):
    def __init__(self, hidden: int, intermediate: int, bits: int) -> None:
        self.gate_proj = nn.Linear(hidden, intermediate, bits=bits, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bits=bits, bias=False)
        self.linear_out = nn.Linear(intermediate, hidden, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "gate_proj.weight": CheckpointBinding(
                    "linear_in.weight", (TensorTransform.narrow(axis=0, start=0, length=intermediate),)
                ),
                "up_proj.weight": CheckpointBinding(
                    "linear_in.weight", (TensorTransform.narrow(axis=0, start=intermediate, length=intermediate),)
                ),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_out(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class FluxDualAttention(nn.Module):
    def __init__(self, config: TransformerConfig, text_length: int, image_length: int, bits: int) -> None:
        self.text_length = text_length
        self.image_length = image_length
        self.total_length = text_length + image_length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.inner_dim = config.inner_dim

        self.to_q = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.to_k = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.to_v = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.add_q_proj = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.add_k_proj = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.add_v_proj = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.to_out = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.to_add_out = nn.Linear(self.inner_dim, self.inner_dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_added_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_added_k = nn.RMSNorm(self.head_dim, eps=config.eps)

        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.inner_dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", proj_tf),
                "to_k.weight": CheckpointBinding("to_k.weight", proj_tf),
                "add_q_proj.weight": CheckpointBinding("add_q_proj.weight", proj_tf),
                "add_k_proj.weight": CheckpointBinding("add_k_proj.weight", proj_tf),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
                "norm_added_q.weight": CheckpointBinding("norm_added_q.weight", norm_tf),
                "norm_added_k.weight": CheckpointBinding("norm_added_k.weight", norm_tf),
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        encoder_hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        img_shape = (1, self.image_length, self.heads, self.head_dim)
        txt_shape = (1, self.text_length, self.heads, self.head_dim)
        img_q = self.norm_q(reshape(self.to_q(hidden), img_shape))
        img_k = self.norm_k(reshape(self.to_k(hidden), img_shape))
        img_v = reshape(self.to_v(hidden), img_shape)
        txt_q = self.norm_added_q(reshape(self.add_q_proj(encoder_hidden), txt_shape))
        txt_k = self.norm_added_k(reshape(self.add_k_proj(encoder_hidden), txt_shape))
        txt_v = reshape(self.add_v_proj(encoder_hidden), txt_shape)

        query = concat((txt_q, img_q), 1)
        key = concat((txt_k, img_k), 1)
        value = transpose(concat((txt_v, img_v), 1), (0, 2, 1, 3))
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = matmul(query, key, precision=HMFP(8, 8))
        probs = softmax(MaskedAdd()(scores, mask), dim=-1)
        attended = reshape(
            transpose(matmul(probs, value, precision=HMFP(8, 8)), (0, 2, 1, 3)),
            (1, self.total_length, self.inner_dim),
        )
        ctx_out = self.to_add_out(Slice(1, 0, self.text_length)(attended))
        img_out = self.to_out(Slice(1, self.text_length, self.total_length)(attended))
        return img_out, ctx_out


class FluxDualBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        text_length: int,
        image_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.dim = config.inner_dim
        self.norm1 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.norm1_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.norm2_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxDualAttention(
            config, text_length, image_length, bits if attention_bits is None else attention_bits
        )
        ffn_wbits = bits if ffn_bits is None else ffn_bits
        self.ff = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_wbits)
        self.ff_context = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_wbits)

    def forward(
        self,
        hidden: Tensor,
        encoder_hidden: Tensor,
        mod_img: Tensor,
        mod_txt: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        d = self.dim
        shift_msa = Slice(-1, 0, d)(mod_img)
        scale_msa = Slice(-1, d, 2 * d)(mod_img)
        gate_msa = Slice(-1, 2 * d, 3 * d)(mod_img)
        shift_mlp = Slice(-1, 3 * d, 4 * d)(mod_img)
        scale_mlp = Slice(-1, 4 * d, 5 * d)(mod_img)
        gate_mlp = Slice(-1, 5 * d, 6 * d)(mod_img)

        c_shift_msa = Slice(-1, 0, d)(mod_txt)
        c_scale_msa = Slice(-1, d, 2 * d)(mod_txt)
        c_gate_msa = Slice(-1, 2 * d, 3 * d)(mod_txt)
        c_shift_mlp = Slice(-1, 3 * d, 4 * d)(mod_txt)
        c_scale_mlp = Slice(-1, 4 * d, 5 * d)(mod_txt)
        c_gate_mlp = Slice(-1, 5 * d, 6 * d)(mod_txt)

        norm_h = add(mul(add(scale_msa, 1.0), self.norm1(hidden)), shift_msa)
        norm_eh = add(mul(add(c_scale_msa, 1.0), self.norm1_context(encoder_hidden)), c_shift_msa)
        img_attn, ctx_attn = self.attn(norm_h, norm_eh, cosine, sine, mask)

        hidden = add(hidden, mul(gate_msa, img_attn))
        hidden = add(hidden, mul(gate_mlp, self.ff(add(mul(self.norm2(hidden), add(scale_mlp, 1.0)), shift_mlp))))
        encoder_hidden = add(encoder_hidden, mul(c_gate_msa, ctx_attn))
        encoder_hidden = add(
            encoder_hidden,
            mul(
                c_gate_mlp,
                self.ff_context(add(mul(self.norm2_context(encoder_hidden), add(c_scale_mlp, 1.0)), c_shift_mlp)),
            ),
        )
        return hidden, encoder_hidden


class FluxParallelAttention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        total_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.total_length = total_length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.inner_dim = config.inner_dim
        self.mlp_dim = config.mlp_hidden_dim
        attn_wbits = bits if attention_bits is None else attention_bits
        ffn_wbits = bits if ffn_bits is None else ffn_bits

        self.to_q = nn.Linear(self.inner_dim, self.inner_dim, bits=attn_wbits, bias=False)
        self.to_k = nn.Linear(self.inner_dim, self.inner_dim, bits=attn_wbits, bias=False)
        self.to_v = nn.Linear(self.inner_dim, self.inner_dim, bits=attn_wbits, bias=False)
        self.mlp_gate_proj = nn.Linear(self.inner_dim, self.mlp_dim, bits=ffn_wbits, bias=False)
        self.mlp_up_proj = nn.Linear(self.inner_dim, self.mlp_dim, bits=ffn_wbits, bias=False)
        self.to_out = nn.Linear(self.inner_dim + self.mlp_dim, self.inner_dim, bits=attn_wbits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)

        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.inner_dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        d = self.inner_dim
        m = self.mlp_dim
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=0, length=d), *proj_tf)
                ),
                "to_k.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=d, length=d), *proj_tf)
                ),
                "to_v.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=2 * d, length=d),)
                ),
                "mlp_gate_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d, length=m),)
                ),
                "mlp_up_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d + m, length=m),)
                ),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
            }
        )

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor) -> Tensor:
        mlp_hidden = mul(silu(self.mlp_gate_proj(hidden)), self.mlp_up_proj(hidden))
        qkv_shape = (1, self.total_length, self.heads, self.head_dim)
        query = self.norm_q(reshape(self.to_q(hidden), qkv_shape))
        key = self.norm_k(reshape(self.to_k(hidden), qkv_shape))
        value = transpose(reshape(self.to_v(hidden), qkv_shape), (0, 2, 1, 3))
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = matmul(query, key, precision=HMFP(8, 8))
        probs = softmax(MaskedAdd()(scores, mask), dim=-1)
        attended = reshape(
            transpose(matmul(probs, value, precision=HMFP(8, 8)), (0, 2, 1, 3)),
            (1, self.total_length, self.inner_dim),
        )
        return self.to_out(concat((attended, mlp_hidden), -1))


class FluxSingleBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        total_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.dim = config.inner_dim
        self.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxParallelAttention(
            config, total_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits
        )

    def forward(
        self, hidden: Tensor, mod_single: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor
    ) -> Tensor:
        d = self.dim
        shift = Slice(-1, 0, d)(mod_single)
        scale = Slice(-1, d, 2 * d)(mod_single)
        gate = Slice(-1, 2 * d, 3 * d)(mod_single)
        norm_h = add(mul(add(scale, 1.0), self.norm(hidden)), shift)
        return add(hidden, mul(gate, self.attn(norm_h, cosine, sine, mask)))


class TransformerInput(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        text_length: int,
        image_length: int,
        axis_lengths: tuple[int, int, int, int],
        bits: int,
    ) -> None:
        self.config = config
        self.text_length = text_length
        self.image_length = image_length
        self.total_length = text_length + image_length
        d = config.inner_dim

        self.time_in = nn.Linear(config.timestep_guidance_channels, d, bits=bits, bias=False)
        self.time_out = nn.Linear(d, d, bits=bits, bias=False)
        self.mod_img = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_txt = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_single = nn.Linear(d, 3 * d, bits=bits, bias=False)
        self.x_embedder = nn.Linear(config.in_channels, d, bits=bits, bias=False)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_1.weight"),
                "time_out.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_2.weight"),
                "mod_img.weight": CheckpointBinding("double_stream_modulation_img.linear.weight"),
                "mod_txt.weight": CheckpointBinding("double_stream_modulation_txt.linear.weight"),
                "mod_single.weight": CheckpointBinding("single_stream_modulation.linear.weight"),
            }
        )
        self.text_cos = DerivedConstant(
            f"dit.rope.text.cos.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, False),
        )
        self.text_sin = DerivedConstant(
            f"dit.rope.text.sin.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, True),
        )
        for axis, width in enumerate(config.axes_dims_rope):
            for kind, sine in (("cos", False), ("sin", True)):
                setattr(
                    self,
                    f"rope_{axis}_{kind}",
                    DerivedConstant(
                        f"dit.rope.axis{axis}.{kind}",
                        (axis_lengths[axis], width),
                        "float16",
                        AxisRopeTable(axis_lengths[axis], width, config.rope_theta, sine),
                    ),
                )

    def _image_rope(self, latent_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines, sines = [], []
        for axis, width in enumerate(self.config.axes_dims_rope):
            indices = reshape(Slice(2, axis, axis + 1)(latent_ids), (self.image_length,))
            for kind, values in (("cos", cosines), ("sin", sines)):
                table = getattr(self, f"rope_{axis}_{kind}").value()
                values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        head_dim = self.config.attention_head_dim
        return (
            reshape(concat((cos_half, cos_half), -1), (1, self.image_length, head_dim)),
            reshape(concat((sin_half, sin_half), -1), (1, self.image_length, head_dim)),
        )

    def forward(
        self,
        latent: Tensor,
        prompt_embeds: Tensor,
        timestep: Tensor,
        latent_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        d = self.config.inner_dim
        temb = self.time_out(silu(self.time_in(timestep)))
        temb_silu = silu(temb)
        mod_img = reshape(self.mod_img(temb_silu), (1, 1, 6 * d))
        mod_txt = reshape(self.mod_txt(temb_silu), (1, 1, 6 * d))
        mod_single = reshape(self.mod_single(temb_silu), (1, 1, 3 * d))
        hidden = self.x_embedder(latent)
        encoder_hidden = self.context_embedder(prompt_embeds)
        img_cos, img_sin = self._image_rope(latent_ids)
        head_dim = self.config.attention_head_dim
        cosine = reshape(concat((self.text_cos.value(), img_cos), 1), (1, self.total_length, 1, head_dim))
        sine = reshape(concat((self.text_sin.value(), img_sin), 1), (1, self.total_length, 1, head_dim))
        return hidden, encoder_hidden, temb, mod_img, mod_txt, mod_single, cosine, sine


class StreamJoin(nn.Model):
    def forward(self, encoder_hidden: Tensor, hidden: Tensor) -> Tensor:
        return concat((encoder_hidden, hidden), 1)


class TransformerOutput(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, image_length: int, bits: int) -> None:
        self.dim = config.inner_dim
        self.text_length = text_length
        self.total_length = text_length + image_length
        self.norm_out = nn.Module()
        self.norm_out.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.norm_out.linear = nn.Linear(self.dim, 2 * self.dim, bits=bits, bias=False)
        self.proj_out = nn.Linear(self.dim, config.out_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, temb: Tensor) -> Tensor:
        d = self.dim
        img = Slice(1, self.text_length, self.total_length)(hidden)
        emb = self.norm_out.linear(silu(temb))
        scale = reshape(Slice(-1, 0, d)(emb), (1, 1, d))
        shift = reshape(Slice(-1, d, 2 * d)(emb), (1, 1, d))
        normed = add(mul(self.norm_out.norm(img), add(scale, 1.0)), shift)
        return self.proj_out(normed)


def build_transformer(
    config: TransformerConfig,
    *,
    image_tokens: int = 1024,
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if image_tokens <= 0 or context_length <= 0 or (context_length + image_tokens) % 64:
        raise ValueError("Flux.2 transformer requires positive token counts with 64-aligned total sequence length")
    axis_lengths = (11, max(1, int(rope_extent[0])), max(1, int(rope_extent[1])), context_length)
    builder = GraphBuilder(bits)
    entry = builder.stage(TransformerInput(config, context_length, image_tokens, axis_lengths, bits))
    dual = builder.stage(
        FluxDualBlock(
            config,
            context_length,
            image_tokens,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "transformer_blocks",
        indices=range(config.num_layers),
    )
    join = tir.stage(StreamJoin().as_block())
    single = builder.stage(
        FluxSingleBlock(
            config,
            context_length + image_tokens,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "single_transformer_blocks",
        indices=range(config.num_single_layers),
    )
    output = builder.stage(TransformerOutput(config, context_length, image_tokens, bits))

    inputs = {
        "latent": tir.TensorSpec((1, image_tokens, config.in_channels)),
        "prompt_embeds": tir.TensorSpec((1, context_length, config.joint_attention_dim)),
        "timestep": tir.TensorSpec((1, config.timestep_guidance_channels)),
        "latent_ids": tir.TensorSpec((1, image_tokens, 4), "int32"),
        "additive_mask": tir.TensorSpec((1, 1, 1, context_length + image_tokens)),
    }
    graph = tir.GraphBuilder(inputs)
    latent, prompt_embeds, timestep, latent_ids, additive_mask = graph.inputs
    hidden, encoder_hidden, temb, mod_img, mod_txt, mod_single, cosine, sine = graph.call(
        entry, latent, prompt_embeds, timestep, latent_ids, outputs=8
    )
    with graph.loop(config.num_layers):
        hidden, encoder_hidden = graph.call(
            dual,
            hidden,
            encoder_hidden,
            mod_img,
            mod_txt,
            cosine,
            sine,
            additive_mask,
            outputs=(hidden, encoder_hidden),
        )
    hidden = graph.call(join, encoder_hidden, hidden, outputs=1)
    with graph.loop(config.num_single_layers):
        hidden = graph.call(
            single,
            hidden,
            mod_single,
            cosine,
            sine,
            additive_mask,
            outputs=(hidden,),
        )
    predict = graph.call(output, hidden, temb, outputs=1)
    program = graph.build({"predict": predict})

    return builder.finish(
        f"transformer_tokens{image_tokens}",
        "transformer",
        program,
        inputs,
        {"predict": tir.TensorSpec((1, image_tokens, config.out_channels))},
    )
