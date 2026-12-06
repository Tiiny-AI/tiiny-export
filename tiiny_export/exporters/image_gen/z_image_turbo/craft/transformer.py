"""Z-Image-Turbo DiT with the same refiner, modulation and attention organization as ONNX."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    Gather,
    MaskedAdd,
    OperandBinding,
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
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import (
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.image_gen.z_image_turbo.fp16_weight_scaling import _BASE_FP16_SCALES


@dataclass(frozen=True)
class TransformerConfig:
    dim: int = 3840
    cap_feat_dim: int = 2560
    in_channels: int = 16
    n_heads: int = 30
    n_kv_heads: int = 30
    n_layers: int = 30
    n_refiner_layers: int = 2
    norm_eps: float = 1e-5
    axes_dims: tuple[int, ...] = (32, 48, 48)
    axes_lens: tuple[int, ...] = (1536, 512, 512)
    rope_theta: float = 256.0

    @classmethod
    def from_dict(cls, config: dict) -> TransformerConfig:
        if config.get("all_patch_size", [2]) != [2] or config.get("all_f_patch_size", [1]) != [1]:
            raise ValueError("only the Turbo spatial-2/temporal-1 patchifier is supported")
        if not config.get("qk_norm", True):
            raise ValueError("Turbo attention requires Q/K normalization")
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        for name in ("axes_dims", "axes_lens"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)

    def __post_init__(self):
        if min(self.dim, self.n_heads, self.n_layers, self.n_refiner_layers) <= 0:
            raise ValueError("transformer dimensions and layer counts must be positive")
        if self.n_heads != self.n_kv_heads or self.dim % self.n_heads:
            raise ValueError("Turbo DiT requires equal query/key head counts dividing dim")
        if len(self.axes_dims) != 3 or len(self.axes_lens) != 3:
            raise ValueError("DiT RoPE requires three axes")
        if sum(self.axes_dims) != self.dim // self.n_heads or any(size <= 0 or size % 2 for size in self.axes_dims):
            raise ValueError("RoPE axis widths must be positive, even and sum to head_dim")
        if self.dim // self.n_heads % 64 or self.in_channels != 16:
            raise ValueError("require 64-aligned head_dim and Turbo's 16 latent channels")

    @property
    def conditioning_dim(self) -> int:
        return min(self.dim, 256)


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


class TransformerAttention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
    ):
        self.length = length
        self.dim = config.dim
        self.heads = config.n_heads
        self.width = config.dim // config.n_heads
        self.to_q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_out = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.width, eps=norm_q_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=norm_k_eps)
        projections = interleaved_to_half_rotate_proj(self.heads, self.width, config.dim)
        norms = interleaved_to_half_rotate_norm(self.width)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", projections),
                "to_k.weight": CheckpointBinding("to_k.weight", projections),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norms),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norms),
            }
        )

    def forward(self, hidden: Tensor, mask: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        query = self.norm_q(reshape(self.to_q(hidden), (1, self.length, self.heads, self.width)))
        key = self.norm_k(reshape(self.to_k(hidden), (1, self.length, self.heads, self.width)))
        value = transpose(reshape(self.to_v(hidden), (1, self.length, self.heads, self.width)), (0, 2, 1, 3))
        cosine = reshape(cosine, (1, self.length, 1, self.width))
        sine = reshape(sine, (1, self.length, 1, self.width))
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = matmul(query, key, precision=HMFP(8, 8))
        probabilities = softmax(MaskedAdd()(scores, mask), dim=-1)
        attended = matmul(probabilities, value, precision=HMFP(8, 8))
        return self.to_out(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.dim)))


class TransformerFFN(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int):
        middle = int(config.dim / 3 * 8)
        self.w1 = nn.Linear(config.dim, middle, bits=bits, bias=False)
        self.w2 = nn.Linear(middle, config.dim, bits=bits, bias=False)
        self.w3 = nn.Linear(config.dim, middle, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(mul(silu(self.w1(hidden)), self.w3(hidden)))


class TransformerLayer(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        modulated: bool,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
        attention_norm2_eps: float | None = None,
        ffn_norm2_eps: float | None = None,
    ):
        self.dim = config.dim
        self.modulated = modulated
        self.attention_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_norm2 = nn.RMSNorm(
            config.dim, eps=config.norm_eps if attention_norm2_eps is None else attention_norm2_eps
        )
        self.ffn_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm2 = nn.RMSNorm(config.dim, eps=config.norm_eps if ffn_norm2_eps is None else ffn_norm2_eps)
        self.attention = TransformerAttention(
            config,
            length,
            bits if attention_bits is None else attention_bits,
            norm_q_eps=norm_q_eps,
            norm_k_eps=norm_k_eps,
        )
        self.feed_forward = TransformerFFN(config, bits if ffn_bits is None else ffn_bits)
        if modulated:
            self.modulation = nn.Linear(config.conditioning_dim, 4 * config.dim, bits=bits)
        bindings = {"attention.to_out.weight": CheckpointBinding("attention.to_out.0.weight")}
        if modulated:
            bindings.update(
                {
                    "modulation.weight": CheckpointBinding("adaLN_modulation.0.weight"),
                    "modulation.bias": CheckpointBinding("adaLN_modulation.0.bias"),
                }
            )
        self.set_checkpoint_bindings(bindings)

    def forward(
        self, hidden: Tensor, mask: Tensor, cosine: Tensor, sine: Tensor, conditioning: Tensor
    ) -> Tensor:
        if self.modulated:
            modulation = reshape(self.modulation(conditioning), (1, 1, 4 * self.dim))
            scale_attention = add(Slice(-1, 0, self.dim)(modulation), 1.0)
            gate_attention = tanh(Slice(-1, self.dim, 2 * self.dim)(modulation))
            scale_mlp = add(Slice(-1, 2 * self.dim, 3 * self.dim)(modulation), 1.0)
            gate_mlp = tanh(Slice(-1, 3 * self.dim, 4 * self.dim)(modulation))
            attended = self.attention(mul(self.attention_norm1(hidden), scale_attention), mask, cosine, sine)
            hidden = add(hidden, mul(gate_attention, self.attention_norm2(attended)))
            feed_forward = self.feed_forward(mul(self.ffn_norm1(hidden), scale_mlp))
            return add(hidden, mul(gate_mlp, self.ffn_norm2(feed_forward)))
        attended = self.attention(self.attention_norm1(hidden), mask, cosine, sine)
        hidden = add(hidden, self.attention_norm2(attended))
        return add(hidden, self.ffn_norm2(self.feed_forward(self.ffn_norm1(hidden))))


class TransformerInput(nn.Model):
    def __init__(
        self, config: TransformerConfig, image_length: int, cap_length: int, axis_lengths: tuple[int, ...], bits: int
    ):
        self.config = config
        self.image_length = image_length
        self.cap_length = cap_length
        self.axis_lengths = axis_lengths
        self.time_in = nn.Linear(256, 1024, bits=bits)
        self.time_out = nn.Linear(1024, config.conditioning_dim, bits=bits)
        self.image_embed = nn.Linear(64, config.dim, bits=bits)
        self.cap_norm = nn.RMSNorm(config.cap_feat_dim, eps=config.norm_eps)
        self.cap_embed = nn.Linear(config.cap_feat_dim, config.dim, bits=bits)
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("t_embedder.mlp.0.weight"),
                "time_in.bias": CheckpointBinding("t_embedder.mlp.0.bias"),
                "time_out.weight": CheckpointBinding("t_embedder.mlp.2.weight"),
                "time_out.bias": CheckpointBinding("t_embedder.mlp.2.bias"),
                "image_embed.weight": CheckpointBinding("all_x_embedder.2-1.weight"),
                "image_embed.bias": CheckpointBinding("all_x_embedder.2-1.bias"),
                "cap_norm.weight": CheckpointBinding("cap_embedder.0.weight"),
                "cap_embed.weight": CheckpointBinding("cap_embedder.1.weight"),
                "cap_embed.bias": CheckpointBinding("cap_embedder.1.bias"),
            }
        )
        for axis, width in enumerate(config.axes_dims):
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

    def rope(self, position_ids: Tensor, length: int) -> tuple[Tensor, Tensor]:
        cosines, sines = [], []
        for axis, width in enumerate(self.config.axes_dims):
            indices = reshape(Slice(1, axis, axis + 1)(position_ids), (length,))
            for kind, values in (("cos", cosines), ("sin", sines)):
                table = getattr(self, f"rope_{axis}_{kind}").value()
                values.append(Slice(-1, 0, width // 2)(Gather(0)(table, indices)))
        cosine, sine = concat(cosines, -1), concat(sines, -1)
        return (
            reshape(concat((cosine, cosine), -1), (1, length, self.config.dim // self.config.n_heads)),
            reshape(concat((sine, sine), -1), (1, length, self.config.dim // self.config.n_heads)),
        )

    def forward(
        self,
        image_tokens: Tensor,
        cap_feats: Tensor,
        x_position_ids: Tensor,
        cap_position_ids: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        conditioning = self.time_out(silu(self.time_in(timestep)))
        image = reshape(self.image_embed(image_tokens), (1, self.image_length, self.config.dim))
        caption = reshape(self.cap_embed(self.cap_norm(cap_feats)), (1, self.cap_length, self.config.dim))
        image_cos, image_sin = self.rope(x_position_ids, self.image_length)
        cap_cos, cap_sin = self.rope(cap_position_ids, self.cap_length)
        return image, caption, conditioning, image_cos, image_sin, cap_cos, cap_sin


class TokenJoin(nn.Model):
    def forward(
        self,
        image: Tensor,
        caption: Tensor,
        image_cos: Tensor,
        image_sin: Tensor,
        cap_cos: Tensor,
        cap_sin: Tensor,
        image_mask: Tensor,
        cap_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            concat((image, caption), 1),
            concat((image_cos, cap_cos), 1),
            concat((image_sin, cap_sin), 1),
            concat((image_mask, cap_mask), -1),
        )


class TransformerOutput(nn.Model):
    def __init__(self, config: TransformerConfig, image_length: int, bits: int):
        self.dim = config.dim
        self.image_length = image_length
        self.modulation = nn.Linear(config.conditioning_dim, config.dim, bits=bits)
        self.norm_final = nn.LayerNorm(config.dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(config.dim, 64, bits=bits)
        self.set_checkpoint_bindings(
            {
                "modulation.weight": CheckpointBinding("adaLN_modulation.1.weight"),
                "modulation.bias": CheckpointBinding("adaLN_modulation.1.bias"),
            }
        )

    def forward(self, hidden: Tensor, conditioning: Tensor) -> Tensor:
        scale = add(reshape(self.modulation(silu(conditioning)), (1, 1, self.dim)), 1.0)
        return Slice(1, 0, self.image_length)(self.linear(mul(self.norm_final(hidden), scale)))


def _stage_scaled_eps(config: TransformerConfig, prefix: str, count: int) -> dict[str, float]:
    entries = [_BASE_FP16_SCALES[f"{prefix}.{index}"] for index in range(count)]
    return {
        "norm_q_eps": 1e-5 * min(entry[0] for entry in entries) ** 2,
        "norm_k_eps": 1e-5 * min(entry[1] for entry in entries) ** 2,
        "attention_norm2_eps": config.norm_eps * min(entry[3] for entry in entries) ** 2,
        "ffn_norm2_eps": config.norm_eps * min(entry[6] for entry in entries) ** 2,
    }


def _scaled_layer_rows(model: TransformerLayer, prefix: str, count: int) -> tuple[nn.ParameterBundle, ...]:
    rows = []
    for index in range(count):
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
