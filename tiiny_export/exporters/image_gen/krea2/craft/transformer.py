"""Krea 2 Transformer2DModel (text fusion + 28-layer single-stream MMDiT with GQA and gated attention)."""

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
    gelu,
    group_matmul,
    matmul,
    mul,
    nn,
    reduce_sum,
    reshape,
    sigmoid,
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
    in_channels: int = 64
    num_layers: int = 28
    attention_head_dim: int = 128
    num_attention_heads: int = 48
    num_key_value_heads: int = 12
    intermediate_size: int = 16384
    timestep_embed_dim: int = 256
    text_hidden_dim: int = 2560
    num_text_layers: int = 12
    text_num_attention_heads: int = 20
    text_num_key_value_heads: int = 20
    text_intermediate_size: int = 6912
    num_layerwise_text_blocks: int = 2
    num_refiner_text_blocks: int = 2
    axes_dims_rope: tuple[int, ...] = (32, 48, 48)
    rope_theta: float = 1000.0
    norm_eps: float = 1e-5

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, config: dict) -> TransformerConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "axes_dims_rope" in values:
            values["axes_dims_rope"] = tuple(int(v) for v in values["axes_dims_rope"])
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.attention_head_dim, self.num_attention_heads, self.num_key_value_heads, self.num_layers) <= 0:
            raise ValueError("Krea 2 transformer dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.attention_head_dim % 64:
            raise ValueError("Krea 2 requires integral GQA and 64-aligned head_dim")
        if len(self.axes_dims_rope) != 3 or sum(self.axes_dims_rope) != self.attention_head_dim:
            raise ValueError("Krea 2 RoPE requires three axes summing to attention_head_dim")
        if self.text_hidden_dim != self.text_num_attention_heads * self.attention_head_dim:
            raise ValueError("Krea 2 text_hidden_dim must equal text_num_attention_heads * attention_head_dim")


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


class Krea2RMSNorm(nn.Module):
    """Krea 2 RMSNorm uses (1 + weight) scaling."""

    def __init__(self, dim: int, eps: float) -> None:
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("weight", (TensorTransform.add(1),))})

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class Krea2SwiGLU(nn.Module):
    def __init__(self, dim: int, intermediate: int, bits: int) -> None:
        self.gate = nn.Linear(dim, intermediate, bits=bits, bias=False)
        self.up = nn.Linear(dim, intermediate, bits=bits, bias=False)
        self.down = nn.Linear(intermediate, dim, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(silu(self.gate(hidden)), self.up(hidden)))


class Krea2Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        batch_size: int,
        seq_len: int,
        eps: float,
        bits: int,
        *,
        use_rope: bool,
        use_mask: bool,
    ) -> None:
        self.dim = dim
        self.heads = num_heads
        self.kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.groups = num_heads // num_kv_heads
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.use_rope = use_rope
        self.use_mask = use_mask

        self.to_q = nn.Linear(dim, num_heads * head_dim, bits=bits, bias=False)
        self.to_k = nn.Linear(dim, num_kv_heads * head_dim, bits=bits, bias=False)
        self.to_v = nn.Linear(dim, num_kv_heads * head_dim, bits=bits, bias=False)
        self.to_gate = nn.Linear(dim, num_heads * head_dim, bits=bits, bias=False)
        self.to_out = nn.Linear(num_heads * head_dim, dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=eps)
        self.norm_k = nn.RMSNorm(head_dim, eps=eps)

        bindings: dict[str, CheckpointBinding] = {"to_out.weight": CheckpointBinding("to_out.0.weight")}
        if use_rope:
            q_tf = interleaved_to_half_rotate_proj(num_heads, head_dim, dim)
            k_tf = interleaved_to_half_rotate_proj(num_kv_heads, head_dim, dim)
            n_tf = (TensorTransform.add(1), *interleaved_to_half_rotate_norm(head_dim))
            bindings.update(
                {
                    "to_q.weight": CheckpointBinding("to_q.weight", q_tf),
                    "to_k.weight": CheckpointBinding("to_k.weight", k_tf),
                    "norm_q.weight": CheckpointBinding("norm_q.weight", n_tf),
                    "norm_k.weight": CheckpointBinding("norm_k.weight", n_tf),
                }
            )
        else:
            bindings.update(
                {
                    "norm_q.weight": CheckpointBinding("norm_q.weight", (TensorTransform.add(1),)),
                    "norm_k.weight": CheckpointBinding("norm_k.weight", (TensorTransform.add(1),)),
                }
            )
        self.set_checkpoint_bindings(bindings)

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor | None = None,
        cosine: Tensor | None = None,
        sine: Tensor | None = None,
    ) -> Tensor:
        b, s = self.batch_size, self.seq_len
        query = self.norm_q(reshape(self.to_q(hidden), (b, s, self.heads, self.head_dim)))
        key = self.norm_k(reshape(self.to_k(hidden), (b, s, self.kv_heads, self.head_dim)))
        value = transpose(reshape(self.to_v(hidden), (b, s, self.kv_heads, self.head_dim)), (0, 2, 1, 3))
        if self.use_rope:
            assert cosine is not None and sine is not None
            query = RoPE()(query, cosine, sine)
            key = RoPE()(key, cosine, sine)
        query = mul(transpose(query, (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(key, (0, 2, 3, 1))
        pv_precision = HMFP(8, 8) if self.seq_len % 64 == 0 else None
        if self.groups == 1:
            scores = matmul(query, key, precision=HMFP(8, 8))
            if self.use_mask:
                assert mask is not None
                scores = MaskedAdd()(scores, mask)
            probs = softmax(scores, dim=-1)
            attended = matmul(probs, value, precision=pv_precision)
        else:
            scores = group_matmul(query, key, self.groups, precision=HMFP(8, 8))
            if self.use_mask:
                assert mask is not None
                scores = MaskedAdd()(scores, mask)
            probs = softmax(scores, dim=-1)
            attended = group_matmul(probs, value, self.groups, precision=pv_precision)
        out = reshape(transpose(attended, (0, 2, 1, 3)), (b, s, self.heads * self.head_dim))
        out = mul(out, sigmoid(self.to_gate(hidden)))
        return self.to_out(out)


class LayerwiseTextBlock(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        dim = config.text_hidden_dim
        self.norm1 = Krea2RMSNorm(dim, config.norm_eps)
        self.norm2 = Krea2RMSNorm(dim, config.norm_eps)
        self.attn = Krea2Attention(
            dim,
            config.text_num_attention_heads,
            config.text_num_key_value_heads,
            config.attention_head_dim,
            batch_size=text_length,
            seq_len=config.num_text_layers,
            eps=config.norm_eps,
            bits=bits,
            use_rope=False,
            use_mask=False,
        )
        self.ff = Krea2SwiGLU(dim, config.text_intermediate_size, bits)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden)))
        return add(hidden, self.ff(self.norm2(hidden)))


class TextLayerProjector(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int) -> None:
        self.text_length = text_length
        self.num_layers = config.num_text_layers
        self.dim = config.text_hidden_dim
        self.projector_weight = nn.Parameter((1, 1, self.num_layers, 1))
        self.set_checkpoint_bindings(
            {
                "projector_weight": CheckpointBinding(
                    "projector.weight", (TensorTransform("reshape", (1, 1, self.num_layers, 1)),)
                )
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        reshaped = reshape(hidden, (1, self.text_length, self.num_layers, self.dim))
        weighted = mul(reshaped, self.projector_weight.value())
        return reshape(reduce_sum(weighted, dim=2, keepdim=False), (1, self.text_length, self.dim))


class RefinerTextBlock(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        dim = config.text_hidden_dim
        self.norm1 = Krea2RMSNorm(dim, config.norm_eps)
        self.norm2 = Krea2RMSNorm(dim, config.norm_eps)
        self.attn = Krea2Attention(
            dim,
            config.text_num_attention_heads,
            config.text_num_key_value_heads,
            config.attention_head_dim,
            batch_size=1,
            seq_len=text_length,
            eps=config.norm_eps,
            bits=bits,
            use_rope=False,
            use_mask=True,
        )
        self.ff = Krea2SwiGLU(dim, config.text_intermediate_size, bits)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), mask=mask))
        return add(hidden, self.ff(self.norm2(hidden)))


class TransformerEntry(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        text_length: int,
        image_length: int,
        axis_lengths: tuple[int, int, int],
        bits: int,
    ) -> None:
        self.config = config
        self.text_length = text_length
        self.total_length = text_length + image_length
        d = config.hidden_size

        self.time_embed = nn.Module()
        self.time_embed.linear_1 = nn.Linear(config.timestep_embed_dim, d, bits=bits, bias=True)
        self.time_embed.linear_2 = nn.Linear(d, d, bits=bits, bias=True)
        self.time_mod_proj = nn.Linear(d, 6 * d, bits=bits, bias=True)
        self.img_in = nn.Linear(config.in_channels, d, bits=bits, bias=True)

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

    def _rope(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines, sines = [], []
        for axis, width in enumerate(self.config.axes_dims_rope):
            indices = reshape(Slice(1, axis, axis + 1)(position_ids), (self.total_length,))
            for kind, values in (("cos", cosines), ("sin", sines)):
                table = getattr(self, f"rope_{axis}_{kind}").value()
                values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        head_dim = self.config.attention_head_dim
        return (
            reshape(concat((cos_half, cos_half), -1), (1, self.total_length, 1, head_dim)),
            reshape(concat((sin_half, sin_half), -1), (1, self.total_length, 1, head_dim)),
        )

    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep_embedding: Tensor,
        position_ids: Tensor,
        encoder_attention_mask: Tensor,
        image_attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        temb = self.time_embed.linear_2(gelu(self.time_embed.linear_1(timestep_embedding), approximate=True))
        temb_mod = self.time_mod_proj(gelu(temb, approximate=True))
        img = self.img_in(hidden_states)
        text_flat = reshape(
            encoder_hidden_states, (self.text_length, self.config.num_text_layers, self.config.text_hidden_dim)
        )
        full_mask = concat((encoder_attention_mask, image_attention_mask), -1)
        cosine, sine = self._rope(position_ids)
        return img, text_flat, temb, temb_mod, full_mask, cosine, sine


class TextProjectionJoin(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.txt_in = nn.Module()
        self.txt_in.norm = Krea2RMSNorm(config.text_hidden_dim, config.norm_eps)
        self.txt_in.linear_1 = nn.Linear(config.text_hidden_dim, config.hidden_size, bits=bits, bias=True)
        self.txt_in.linear_2 = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)

    def forward(self, text: Tensor, img: Tensor) -> Tensor:
        proj = self.txt_in.linear_2(gelu(self.txt_in.linear_1(self.txt_in.norm(text)), approximate=True))
        return concat((proj, img), 1)


class Krea2TransformerBlock(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        total_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        d = config.hidden_size
        self.dim = d
        self.scale_shift_table = nn.Parameter((1, 1, 6 * d))
        self.norm1 = Krea2RMSNorm(d, config.norm_eps)
        self.norm2 = Krea2RMSNorm(d, config.norm_eps)
        self.attn = Krea2Attention(
            d,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.attention_head_dim,
            batch_size=1,
            seq_len=total_length,
            eps=config.norm_eps,
            bits=bits if attention_bits is None else attention_bits,
            use_rope=True,
            use_mask=True,
        )
        self.ff = Krea2SwiGLU(d, config.intermediate_size, bits if ffn_bits is None else ffn_bits)
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 1, 6 * d)),)
                )
            }
        )

    def forward(
        self,
        hidden: Tensor,
        temb_mod: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
    ) -> Tensor:
        d = self.dim
        mod = add(temb_mod, self.scale_shift_table.value())
        prescale = Slice(-1, 0, d)(mod)
        preshift = Slice(-1, d, 2 * d)(mod)
        pregate = Slice(-1, 2 * d, 3 * d)(mod)
        postscale = Slice(-1, 3 * d, 4 * d)(mod)
        postshift = Slice(-1, 4 * d, 5 * d)(mod)
        postgate = Slice(-1, 5 * d, 6 * d)(mod)

        x = add(mul(add(prescale, 1.0), self.norm1(hidden)), preshift)
        hidden = add(hidden, mul(pregate, self.attn(x, mask=mask, cosine=cosine, sine=sine)))
        x = add(mul(add(postscale, 1.0), self.norm2(hidden)), postshift)
        return add(hidden, mul(postgate, self.ff(x)))


class Krea2FinalLayer(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, image_length: int, bits: int) -> None:
        self.text_length = text_length
        self.total_length = text_length + image_length
        d = config.hidden_size
        self.scale_shift_table = nn.Parameter((1, 2, d))
        self.norm = Krea2RMSNorm(d, config.norm_eps)
        self.linear = nn.Linear(d, config.in_channels, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 2, d)),)
                )
            }
        )

    def forward(self, hidden: Tensor, temb: Tensor) -> Tensor:
        img = Slice(1, self.text_length, self.total_length)(hidden)
        mod = add(temb, self.scale_shift_table.value())
        scale = Slice(1, 0, 1)(mod)
        shift = Slice(1, 1, 2)(mod)
        return self.linear(add(mul(add(scale, 1.0), self.norm(img)), shift))


def build_transformer(
    config: TransformerConfig,
    *,
    image_size: tuple[int, int] = (512, 512),
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    height, width = image_size
    if min(height, width) <= 0 or height % 16 or width % 16 or context_length <= 0 or context_length % 64:
        raise ValueError("Krea 2 requires 16-aligned image size and 64-aligned context_length")
    image_tokens = (height // 16) * (width // 16)
    total_tokens = context_length + image_tokens
    axis_lengths = (1, max(height // 16, rope_extent[0]), max(width // 16, rope_extent[1]))

    builder = GraphBuilder(bits)
    entry = builder.stage(TransformerEntry(config, context_length, image_tokens, axis_lengths, bits))
    layerwise = builder.stage(
        LayerwiseTextBlock(config, context_length, bits),
        "text_fusion.layerwise_blocks",
        indices=range(config.num_layerwise_text_blocks),
    )
    project = builder.stage(TextLayerProjector(config, context_length), "text_fusion")
    refiner = builder.stage(
        RefinerTextBlock(config, context_length, bits),
        "text_fusion.refiner_blocks",
        indices=range(config.num_refiner_text_blocks),
    )
    join = builder.stage(TextProjectionJoin(config, bits))
    blocks = builder.stage(
        Krea2TransformerBlock(
            config,
            total_tokens,
            bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "transformer_blocks",
        indices=range(config.num_layers),
    )
    output = builder.stage(Krea2FinalLayer(config, context_length, image_tokens, bits), "final_layer")

    inputs = {
        "hidden_states": tir.TensorSpec((1, image_tokens, config.in_channels)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.num_text_layers, config.text_hidden_dim)),
        "timestep_embedding": tir.TensorSpec((1, 1, config.timestep_embed_dim)),
        "position_ids": tir.TensorSpec((total_tokens, 3), "int32"),
        "encoder_attention_mask": tir.TensorSpec((1, 1, 1, context_length)),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_tokens)),
    }
    graph = tir.GraphBuilder(inputs)
    (
        hidden_states,
        encoder_hidden_states,
        timestep_embedding,
        position_ids,
        encoder_attention_mask,
        image_attention_mask,
    ) = graph.inputs
    img, text_flat, temb, temb_mod, full_mask, cosine, sine = graph.call(
        entry,
        hidden_states,
        encoder_hidden_states,
        timestep_embedding,
        position_ids,
        encoder_attention_mask,
        image_attention_mask,
        outputs=7,
    )
    with graph.loop(config.num_layerwise_text_blocks):
        text_flat = graph.call(layerwise, text_flat, outputs=(text_flat,))
    text = graph.call(project, text_flat, outputs=1)
    with graph.loop(config.num_refiner_text_blocks):
        text = graph.call(refiner, text, encoder_attention_mask, outputs=(text,))
    hidden = graph.call(join, text, img, outputs=1)
    with graph.loop(config.num_layers):
        hidden = graph.call(blocks, hidden, temb_mod, cosine, sine, full_mask, outputs=(hidden,))
    sample = graph.call(output, hidden, temb, outputs=1)
    program = graph.build({"sample": sample})

    return builder.finish(
        f"transformer_{context_length}_{width}x{height}",
        "transformer",
        program,
        inputs,
        {"sample": tir.TensorSpec((1, image_tokens, config.in_channels))},
    )
