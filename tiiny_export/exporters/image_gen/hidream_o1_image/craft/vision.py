"""HiDream-O1-Image Dev Qwen3-VL vision encoder Craft layers and composer (post-patch-embed)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    MaskedAdd,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    reduce_sum,
    reshape,
    slice_tensor,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    depth: int = 27
    num_heads: int = 16
    out_hidden_size: int = 4096
    patch_size: int = 16
    temporal_patch_size: int = 2
    in_channels: int = 3
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)

    @classmethod
    def from_dict(cls, data: dict) -> VisionConfig:
        data = data.get("vision_config", data)
        values = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        if "deepstack_visual_indexes" in values:
            values["deepstack_visual_indexes"] = tuple(values["deepstack_visual_indexes"])
        return cls(**values)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return (self.head_dim + 63) // 64 * 64

    def __post_init__(self) -> None:
        if self.spatial_merge_size != 2 or self.hidden_size % self.num_heads:
            raise ValueError("HiDream vision requires 2x2 merge blocks and integral head_dim")
        if self.head_dim % 4 or len(self.deepstack_visual_indexes) != 3:
            raise ValueError("HiDream vision rotary width must divide by 4 with 3 DeepStack taps")
        if tuple(sorted(set(self.deepstack_visual_indexes))) != self.deepstack_visual_indexes:
            raise ValueError("DeepStack tap layers must be unique and increasing")
        if not 0 <= min(self.deepstack_visual_indexes) <= max(self.deepstack_visual_indexes) < self.depth:
            raise ValueError("DeepStack taps must lie within vision depth")


@dataclass(frozen=True)
class VisionRopeTable:
    config: VisionConfig
    maximum: int
    axis: int
    sine: bool

    def build(self) -> np.ndarray:
        head, width = self.config.head_dim, self.config.padded_head_dim
        inv = 1.0 / (10000.0 ** (np.arange(0, head // 2, 2, dtype=np.float32) / (head // 2)))
        angles = np.outer(np.arange(self.maximum, dtype=np.float32), inv)
        result = np.zeros((self.maximum, width // 2), np.float16)
        result[:, self.axis * (head // 4) : (self.axis + 1) * (head // 4)] = (
            np.sin(angles) if self.sine else np.cos(angles)
        ).astype(np.float16)
        return np.ascontiguousarray(np.concatenate((result, result), axis=-1))


class VisionInput(nn.Model):
    """Add bilinearly interpolated position embeddings and look up 2-D rotary tables.

    Note: HiDream executes ``patch_embed.proj`` on CPU via ``vision_patch_embed.safetensors``,
    so ``hidden_states`` arrives already projected to ``(max_patch_tokens, hidden_size)``.
    """

    def __init__(self, config: VisionConfig, length: int, max_grid_hw: int) -> None:
        self.config = config
        self.length = length
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        table_shape = (max_grid_hw, config.padded_head_dim)
        self.cos_table_row = DerivedConstant(
            "hidream.vision.rope.0.cos", table_shape, "float16", VisionRopeTable(config, max_grid_hw, 0, False)
        )
        self.sin_table_row = DerivedConstant(
            "hidream.vision.rope.0.sin", table_shape, "float16", VisionRopeTable(config, max_grid_hw, 0, True)
        )
        self.cos_table_col = DerivedConstant(
            "hidream.vision.rope.1.cos", table_shape, "float16", VisionRopeTable(config, max_grid_hw, 1, False)
        )
        self.sin_table_col = DerivedConstant(
            "hidream.vision.rope.1.sin", table_shape, "float16", VisionRopeTable(config, max_grid_hw, 1, True)
        )

    def forward(
        self,
        hidden: Tensor,
        indices: Tensor,
        weights: Tensor,
        positions: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        embedding = mul(self.pos_embed(indices), reshape(weights, (4, self.length, 1)))
        hidden = mul(add(hidden, reduce_sum(embedding, dim=0, keepdim=False)), valid)
        row = reshape(slice_tensor(positions, 1, 0, 1), (self.length,))
        column = reshape(slice_tensor(positions, 1, 1, 2), (self.length,))
        cosine = add(
            gather(self.cos_table_row.value(), row, dim=0),
            gather(self.cos_table_col.value(), column, dim=0),
        )
        sine = add(
            gather(self.sin_table_row.value(), row, dim=0),
            gather(self.sin_table_col.value(), column, dim=0),
        )
        shape = (1, 1, self.length, self.config.padded_head_dim)
        return hidden, reshape(cosine, shape), reshape(sine, shape)


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig, length: int, bits: int) -> None:
        self.config = config
        self.length = length
        hidden = config.hidden_size
        packed = config.num_heads * config.padded_head_dim
        self.q_proj = nn.Linear(hidden, packed, bits=bits, bias=True)
        self.k_proj = nn.Linear(hidden, packed, bits=bits, bias=True)
        self.v_proj = nn.Linear(hidden, packed, bits=bits, bias=True)
        self.proj = nn.Linear(packed, hidden, bits=bits, bias=True)
        self.rope = RoPE()
        self.masked_add = MaskedAdd()
        self._configure_bindings(config)

    def _configure_bindings(self, config: VisionConfig) -> None:
        hidden, head, padded = config.hidden_size, config.head_dim, config.padded_head_dim
        packed = config.num_heads * padded
        bindings: dict[str, CheckpointBinding] = {}
        for index, name in enumerate(("q_proj", "k_proj", "v_proj")):
            for field in ("weight", "bias"):
                tail = (hidden,) if field == "weight" else ()
                shape = (config.num_heads, 2, head // 2, *tail) if index < 2 else (config.num_heads, head, *tail)
                axis, amount = (2, (padded - head) // 2) if index < 2 else (1, padded - head)
                bindings[f"{name}.{field}"] = CheckpointBinding(
                    f"qkv.{field}",
                    (
                        TensorTransform.narrow(axis=0, start=index * hidden, length=hidden),
                        TensorTransform("reshape", shape),
                        TensorTransform.pad(axis=axis, after=amount),
                        TensorTransform("reshape", (packed, *tail)),
                    ),
                )
        bindings["proj.weight"] = CheckpointBinding(
            "proj.weight",
            (
                TensorTransform("reshape", (hidden, config.num_heads, head)),
                TensorTransform.pad(axis=2, after=padded - head),
                TensorTransform("reshape", (hidden, packed)),
            ),
        )
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor) -> Tensor:
        heads, width = self.config.num_heads, self.config.padded_head_dim
        shape = (1, self.length, heads, width)
        query = transpose(reshape(self.q_proj(hidden), shape), (0, 2, 1, 3))
        key = transpose(reshape(self.k_proj(hidden), shape), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), shape), (0, 2, 1, 3))

        query = mul(self.rope(query, cosine, sine), self.config.head_dim**-0.5)
        key = transpose(self.rope(key, cosine, sine), (0, 1, 3, 2))
        scores = matmul(query, key, precision=HMFP(8, 8))
        probability = softmax(self.masked_add(scores, mask), dim=-1)
        pv_prec = HMFP(8, 8) if self.length % 64 == 0 else None
        output = matmul(probability, value, precision=pv_prec)
        merged = reshape(transpose(output, (0, 2, 1, 3)), (self.length, heads * width))
        return self.proj(merged)


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig, bits: int) -> None:
        intermediate = (config.intermediate_size + 63) // 64 * 64
        self.linear_fc1 = nn.Linear(config.hidden_size, intermediate, bits=bits, bias=True)
        self.linear_fc2 = nn.Linear(intermediate, config.hidden_size, bits=bits, bias=True)
        self._configure_bindings(intermediate - config.intermediate_size)

    def _configure_bindings(self, pad_amount: int) -> None:
        self.set_checkpoint_bindings(
            {
                "linear_fc1.weight": CheckpointBinding(
                    "linear_fc1.weight", (TensorTransform.pad(axis=0, after=pad_amount),)
                ),
                "linear_fc1.bias": CheckpointBinding(
                    "linear_fc1.bias", (TensorTransform.pad(axis=0, after=pad_amount),)
                ),
                "linear_fc2.weight": CheckpointBinding(
                    "linear_fc2.weight", (TensorTransform.pad(axis=1, after=pad_amount),)
                ),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        activated = gelu(self.linear_fc1(hidden), approximate=True)
        return self.linear_fc2(activated)


class VisionLayer(nn.Model):
    def __init__(
        self,
        config: VisionConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6, force_fp32=True)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6, force_fp32=True)
        self.attn = VisionAttention(config, length, bits if attention_bits is None else attention_bits)
        self.mlp = VisionMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor, valid: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), cosine, sine, mask))
        mlp_out = self.mlp(self.norm2(hidden))
        return mul(add(hidden, mlp_out), valid)


class VisionMerger(nn.Model):
    def __init__(self, config: VisionConfig, length: int, bits: int, *, postshuffle: bool) -> None:
        self.rows = length // 4
        self.width = 4 * config.hidden_size
        self.postshuffle = postshuffle
        self.norm = nn.LayerNorm(self.width if postshuffle else config.hidden_size, eps=1e-6, force_fp32=True)
        self.linear_fc1 = nn.Linear(self.width, self.width, bits=bits, bias=True)
        self.linear_fc2 = nn.Linear(self.width, config.out_hidden_size, bits=bits, bias=True)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.postshuffle:
            hidden = reshape(hidden, (self.rows, self.width))
        hidden = reshape(self.norm(hidden), (self.rows, self.width))
        return self.linear_fc2(gelu(self.linear_fc1(hidden)))


def compose_vision(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VisionConfig,
    *,
    hidden_states: tir.TensorHandle,
    pos_indices: tir.TensorHandle,
    pos_weights: tir.TensorHandle,
    rotary_pos_ids: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    valid_patch_mask: tir.TensorHandle,
    length: int,
    max_grid_hw: int,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> tuple[tir.TensorHandle, tir.TensorHandle, tir.TensorHandle, tir.TensorHandle]:
    """Register HiDream vision entry, segmented block loops, and DeepStack mergers."""
    entry = builder.stage(VisionInput(config, length, max_grid_hw), "model.visual")
    taps = tuple(
        builder.stage(
            VisionMerger(config, length, bits, postshuffle=True),
            f"model.visual.deepstack_merger_list.{index}",
        )
        for index in range(3)
    )
    merger = builder.stage(VisionMerger(config, length, bits, postshuffle=False), "model.visual.merger")

    h, cosine, sine = graph.call(
        entry,
        hidden_states,
        pos_indices,
        pos_weights,
        rotary_pos_ids,
        valid_patch_mask,
        outputs=3,
    )

    tap_index_map = {layer_idx: tap_idx for tap_idx, layer_idx in enumerate(config.deepstack_visual_indexes)}
    boundaries = sorted({*config.deepstack_visual_indexes, config.depth - 1})
    features: dict[int, tir.TensorHandle] = {}
    seg_start = 0
    for seg_end in boundaries:
        seg_count = seg_end - seg_start + 1
        seg_stage = builder.stage(
            VisionLayer(config, length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
            "model.visual.blocks",
            indices=range(seg_start, seg_end + 1),
        )
        if seg_count > 1:
            with graph.loop(seg_count):
                h = graph.call(seg_stage, h, cosine, sine, attention_mask, valid_patch_mask, outputs=(h,))
        else:
            h = graph.call(seg_stage, h, cosine, sine, attention_mask, valid_patch_mask, outputs=1)
        if seg_end in tap_index_map:
            tap_idx = tap_index_map[seg_end]
            features[tap_idx] = graph.call(taps[tap_idx], h, outputs=1)
        seg_start = seg_end + 1

    pooler_output = graph.call(merger, h, outputs=1)
    return pooler_output, features[0], features[1], features[2]
