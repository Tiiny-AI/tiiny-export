"""Native dense attention and windowed PostAttention/FFN for the image DiT ABI."""

from __future__ import annotations

from tiiny_craft import (
    CheckpointBinding,
    Slice,
    Tensor,
    add,
    full,
    greater,
    mul,
    nn,
    reshape,
    silu,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import pack_kv_if_hmfp8
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dit import (
    DiTConfig,
    H3DenoiserEntry,
    H3DenoiserExit,
    H3DenoiserFeedForward,
    H3DenoiserOutputProjection,
    H3DenoiserQKV,
    _select_modulation,
)


class ImageEntry(H3DenoiserEntry):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        super().__init__(config, bits)
        self.length = length

    def forward(
        self,
        hidden: Tensor,
        features: Tensor,
        cosine: Tensor,
        sine: Tensor,
        selector: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hidden, temb, cosine, sine = super().forward(hidden, features, cosine, sine)
        # The scheduler pins this first result to 128C; windows never cut its last-axis blocks.
        selector = transpose(reshape(selector, (self.length // 64, 64, 6)), (2, 0, 1))
        return selector, hidden, temb, cosine, sine


class ImageExit(H3DenoiserExit):
    def forward(self, hidden: Tensor, temb: Tensor, selector: Tensor) -> Tensor:
        selector = reshape(transpose(selector, (1, 2, 0)), (self.length, 6))
        return super().forward(hidden, temb, selector)


class ImageModulation(nn.Model):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.width = config.hidden_size
        self.adaln_proj = nn.Linear(config.time_embed_dim, 18 * self.width, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "adaln_proj.weight": CheckpointBinding("adaln_proj.linear.weight"),
                "adaln_proj.bias": CheckpointBinding("adaln_proj.linear.bias"),
            }
        )

    def forward(self, temb: Tensor) -> Tensor:
        return reshape(self.adaln_proj(silu(temb)), (6, 6, self.width))


class ImageQKV(nn.Model):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.width = config.hidden_size
        self.scale = config.attention_head_dim**-0.5
        self.norm1 = nn.RMSNorm(self.width, eps=config.norm_eps / config.residual_scale**2)
        self.attn = H3DenoiserQKV(config, length, bits)

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        selector: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        cols = tuple(reshape(Slice(0, row, row + 1)(selector), (1, self.length, 1)) for row in range(6))
        shift = _select_modulation(cols, modulation, 0, self.width)
        scale = _select_modulation(cols, modulation, 1, self.width)
        normalized = add(mul(self.norm1(hidden), add(scale, 1.0)), shift)
        query, key, value = self.attn(normalized, cosine, sine)
        # Masked tokens must not set the shared exponent of a valid V packing group.
        keep = transpose(greater(mask, FP16_MASK_FLOOR), (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        key, value = pack_kv_if_hmfp8(where(keep, key, zero), where(keep, value, zero), kv_precision="hmfp8")
        return mul(query, self.scale), key, value


class ImagePostAttention(nn.Model):
    def __init__(self, config: DiTConfig, length: int, attention_bits: int, ffn_bits: int) -> None:
        self.length = length
        self.width = config.hidden_size
        self.inner = config.num_attention_heads * config.attention_head_dim
        self.attn = H3DenoiserOutputProjection(config, attention_bits)
        self.norm2 = nn.RMSNorm(self.width, eps=config.norm_eps / config.residual_scale**2)
        self.ff = H3DenoiserFeedForward(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, selector: Tensor) -> Tensor:
        cols = tuple(reshape(Slice(0, row, row + 1)(selector), (1, self.length, 1)) for row in range(6))
        gate1 = _select_modulation(cols, modulation, 2, self.width)
        # Read a BHSD window with its parent's head stride; transpose before o_proj in this block.
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.inner))
        residual = add(hidden, mul(self.attn(merged), gate1))
        shift2 = _select_modulation(cols, modulation, 3, self.width)
        scale2 = _select_modulation(cols, modulation, 4, self.width)
        gate2 = _select_modulation(cols, modulation, 5, self.width)
        normalized = add(mul(self.norm2(residual), add(scale2, 1.0)), shift2)
        return add(residual, mul(self.ff(normalized), gate2))
