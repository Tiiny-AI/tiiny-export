"""MiniMax H3 Image Qwen3-VL vision encoder with 72->128 head padding and 3 DeepStack taps."""

from __future__ import annotations

from dataclasses import dataclass, replace

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    gelu,
    mul,
    nn,
    reduce_sum,
    reshape,
    transpose,
)


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    depth: int = 27
    in_channels: int = 3
    temporal_patch_size: int = 2
    patch_size: int = 16
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 5120
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)
    layer_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, data: dict) -> VisionConfig:
        vis = data.get("vision_config", data)
        values = {name: vis[name] for name in cls.__dataclass_fields__ if name in vis and vis[name] is not None}
        if "deepstack_visual_indexes" in values:
            values["deepstack_visual_indexes"] = tuple(int(v) for v in values["deepstack_visual_indexes"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_heads,
                self.depth,
                self.in_channels,
                self.temporal_patch_size,
                self.patch_size,
                self.spatial_merge_size,
                self.num_position_embeddings,
                self.out_hidden_size,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image vision dimensions must be positive")
        if self.hidden_size % self.num_heads:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        if self.source_head_dim % 2:
            raise ValueError("vision source_head_dim must be even")
        if len(self.deepstack_visual_indexes) != 3 or list(self.deepstack_visual_indexes) != sorted(
            set(self.deepstack_visual_indexes)
        ):
            raise ValueError("vision encoder requires three strictly increasing deepstack indices")
        if any(not 0 <= index < self.depth for index in self.deepstack_visual_indexes):
            raise ValueError("deepstack index out of range")

    @property
    def source_head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return ((self.source_head_dim + 63) // 64) * 64

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def merge_area(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_area


class H3VisionEntry(nn.Model):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        if config.patch_input_dim % 64 == 0:
            self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=True, bits=bits)
        else:
            self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=True, precision=None)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    "model.visual.patch_embed.proj.weight",
                    (TensorTransform("reshape", (config.hidden_size, config.patch_input_dim)),),
                    absolute=True,
                ),
                "patch_embed.bias": CheckpointBinding("model.visual.patch_embed.proj.bias", absolute=True),
                "pos_embed.weight": CheckpointBinding("model.visual.pos_embed.weight", absolute=True),
            }
        )

    def forward(
        self,
        pixel_values: Tensor,
        pos_indices: Tensor,
        pos_weights: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        valid_patch_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        positions = reduce_sum(
            mul(self.pos_embed(pos_indices), reshape(pos_weights, (self.patches, 4, 1))),
            dim=1,
        )
        hidden = mul(add(self.patch_embed(pixel_values), positions), valid_patch_mask)
        cos_t = transpose(rope_cos, (0, 2, 1, 3))
        sin_t = transpose(rope_sin, (0, 2, 1, 3))
        return hidden, cos_t, sin_t


class H3VisionQKV(nn.Module):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        source_head = config.source_head_dim
        half = source_head // 2
        pad_half = (self.head_dim - source_head) // 2
        inner = self.heads * self.head_dim
        source_inner = self.heads * source_head

        self.q_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)
        self.k_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)
        self.v_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)

        bindings: dict[str, CheckpointBinding] = {}
        for part, name in enumerate(("q_proj", "k_proj", "v_proj")):
            weight_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            bias_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            if pad_half > 0:
                weight_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half, config.hidden_size)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner, config.hidden_size)),
                    ]
                )
                bias_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner,)),
                    ]
                )
            bindings[f"{name}.weight"] = CheckpointBinding("qkv.weight", tuple(weight_transforms))
            bindings[f"{name}.bias"] = CheckpointBinding("qkv.bias", tuple(bias_transforms))

        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = reshape(self.q_proj(hidden), (1, self.patches, self.heads, self.head_dim))
        key = reshape(self.k_proj(hidden), (1, self.patches, self.heads, self.head_dim))
        value = transpose(reshape(self.v_proj(hidden), (1, self.patches, self.heads, self.head_dim)), (0, 2, 1, 3))
        query = transpose(RoPE()(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(RoPE()(key, rope_cos, rope_sin), (0, 2, 1, 3))
        return query, key, value


class H3VisionOutput(nn.Module):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        self.inner = config.num_heads * config.padded_head_dim
        self.proj = nn.Linear(self.inner, config.hidden_size, bias=True, bits=bits)
        half = config.source_head_dim // 2
        pad_half = (config.padded_head_dim - config.source_head_dim) // 2
        bindings = {}
        if pad_half > 0:
            inner = self.inner
            bindings["proj.weight"] = CheckpointBinding(
                "proj.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, config.num_heads, 2, half)),
                    TensorTransform.pad(axis=3, before=0, after=pad_half),
                    TensorTransform("reshape", (config.hidden_size, inner)),
                ),
            )
        else:
            bindings["proj.weight"] = CheckpointBinding("proj.weight")
        bindings["proj.bias"] = CheckpointBinding("proj.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, context: Tensor) -> Tensor:
        return self.proj(reshape(transpose(context, (0, 2, 1, 3)), (self.patches, self.inner)))


class H3VisionAttention(H3VisionQKV):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        super().__init__(config, patches, bits)
        output = H3VisionOutput(config, patches, bits)
        self.proj = output.proj
        # These declarations stay relative to each block's attn checkpoint namespace.
        self.set_checkpoint_bindings(
            {
                key: replace(binding, absolute=False)
                for key, binding in {**self.checkpoint_bindings(), **output.checkpoint_bindings()}.items()
            }
        )
        # Keep the ORIGINAL scale (1 / sqrt(72)) despite zero-padded head channels.
        self.attention = FlashAttention(self.heads, is_causal=False, scale=config.source_head_dim**-0.5)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        query, key, value = super().forward(hidden, rope_cos, rope_sin)
        attended = self.attention(query, key, value, mask=attention_mask)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (self.patches, self.heads * self.head_dim))
        return self.proj(merged)


class H3VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig, bits: int) -> None:
        padded_inter = ((config.intermediate_size + 63) // 64) * 64
        pad_tail = padded_inter - config.intermediate_size
        self.linear_fc1 = nn.Linear(config.hidden_size, padded_inter, bias=True, bits=bits)
        self.linear_fc2 = nn.Linear(padded_inter, config.hidden_size, bias=True, bits=bits)
        if pad_tail > 0:
            # Zero-padding fc1 out + fc2 in preserves exact output since gelu(0) == 0.
            self.set_checkpoint_bindings(
                {
                    "linear_fc1.weight": CheckpointBinding(
                        "linear_fc1.weight", (TensorTransform.pad(axis=0, before=0, after=pad_tail),)
                    ),
                    "linear_fc1.bias": CheckpointBinding(
                        "linear_fc1.bias", (TensorTransform.pad(axis=0, before=0, after=pad_tail),)
                    ),
                    "linear_fc2.weight": CheckpointBinding(
                        "linear_fc2.weight", (TensorTransform.pad(axis=1, before=0, after=pad_tail),)
                    ),
                    "linear_fc2.bias": CheckpointBinding("linear_fc2.bias"),
                }
            )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_fc2(gelu(self.linear_fc1(hidden), approximate=True))


class H3VisionBlock(nn.Model):
    def __init__(
        self,
        config: VisionConfig,
        patches: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = H3VisionAttention(config, patches, bits if attention_bits is None else attention_bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = H3VisionMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
        valid_patch_mask: Tensor,
    ) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), rope_cos, rope_sin, attention_mask))
        hidden = add(hidden, self.mlp(self.norm2(hidden)))
        return mul(hidden, valid_patch_mask)


class H3VisionMerger(nn.Model):
    def __init__(
        self,
        config: VisionConfig,
        patches: int,
        bits: int,
        *,
        use_postshuffle_norm: bool,
    ) -> None:
        self.merged_tokens = patches // config.merge_area
        self.merged_dim = config.merged_dim
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else config.hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=config.layer_norm_eps)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_fc2 = nn.Linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.use_postshuffle_norm:
            merged = self.norm(reshape(hidden, (self.merged_tokens, self.merged_dim)))
        else:
            merged = reshape(self.norm(hidden), (self.merged_tokens, self.merged_dim))
        return self.linear_fc2(gelu(self.linear_fc1(merged), approximate=False))
