"""MiniMax H3 Image DiT denoiser (50L + 6-head PDD) and image patch projection."""

from __future__ import annotations

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    mul,
    nn,
    reduce_sum,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder


@dataclass(frozen=True)
class DiTConfig:
    hidden_size: int = 5376
    num_layers: int = 50
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    in_channels: int = 24
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    num_pdd_heads: int = 6
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    residual_scale: float = 1024.0

    @classmethod
    def from_dict(cls, data: dict) -> DiTConfig:
        values = {name: data[name] for name in cls.__dataclass_fields__ if name in data and data[name] is not None}
        if "patch_size" in values:
            values["patch_size"] = tuple(int(v) for v in values["patch_size"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.num_layers,
                self.num_attention_heads,
                self.attention_head_dim,
                self.ffn_dim,
                self.in_channels,
                self.freq_dim,
                self.time_embed_hidden_dim,
                self.time_embed_dim,
                self.rope_freq_dim,
                self.num_pdd_heads,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image DiT dimensions and layer counts must be positive")
        if self.attention_head_dim % 64 or not 0 < self.rotary_dim <= self.attention_head_dim or self.rotary_dim % 2:
            raise ValueError("MiniMax H3 Image DiT requires 64-aligned heads and even partial rotary_dim")
        integer = int(self.residual_scale)
        if self.residual_scale != integer or integer < 1 or integer & (integer - 1):
            raise ValueError("residual_scale must be a positive power of two")

    @property
    def rotary_dim(self) -> int:
        return 6 * self.rope_freq_dim

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]


def _partial_rope_permutation(head_dim: int, rotary_dim: int) -> tuple[int, ...]:
    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    return (
        *range(0, half),
        *range(rotary_dim, rotary_dim + tail // 2),
        *range(half, rotary_dim),
        *range(rotary_dim + tail // 2, head_dim),
    )


class H3ImageProjection(nn.Model):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        if config.patch_dim % 64 == 0:
            self.proj_in = nn.Linear(config.patch_dim, config.hidden_size, bias=True, bits=bits)
        else:
            # patch_dim=96 is not a multiple of 64; keep this tiny patch projection in FP16.
            self.proj_in = nn.Linear(config.patch_dim, config.hidden_size, bias=True, precision=None)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "proj_in.weight": CheckpointBinding("proj_in.weight", absolute=True),
                "proj_in.bias": CheckpointBinding("proj_in.bias", absolute=True),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return self.proj_in(image_tokens)


class H3DenoiserEntry(nn.Module):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.residual_multiplier = 1.0 / config.residual_scale
        self.linear_1 = nn.Linear(config.freq_dim, config.time_embed_hidden_dim, bias=True, bits=bits)
        self.linear_2 = nn.Linear(config.time_embed_hidden_dim, config.time_embed_dim, bias=True, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "linear_1.weight": CheckpointBinding("time_embedder.linear_1.weight", absolute=True),
                "linear_1.bias": CheckpointBinding("time_embedder.linear_1.bias", absolute=True),
                "linear_2.weight": CheckpointBinding("time_embedder.linear_2.weight", absolute=True),
                "linear_2.bias": CheckpointBinding("time_embedder.linear_2.bias", absolute=True),
            }
        )


class H3DenoiserQKV(nn.Module):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.width = config.attention_head_dim
        inner = self.heads * self.width
        self.to_q = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.to_k = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.to_v = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.norm_q = nn.RMSNorm(self.width, eps=config.qk_norm_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=config.qk_norm_eps)
        self.rope = RoPE()
        self._configure_bindings(config)

    def _configure_bindings(self, config: DiTConfig) -> None:
        inner = self.heads * self.width
        perm = _partial_rope_permutation(self.width, config.rotary_dim)
        qk_layout = (
            TensorTransform("reshape", (self.heads, self.width, config.hidden_size)),
            TensorTransform.take(axis=1, indices=perm),
            TensorTransform("reshape", (inner, config.hidden_size)),
        )
        norm_layout = (TensorTransform.take(axis=0, indices=perm),)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", qk_layout),
                "to_k.weight": CheckpointBinding("to_k.weight", qk_layout),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_layout),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_layout),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.length, self.heads, self.width)
        q_normed = self.norm_q(reshape(self.to_q(hidden), shape))
        k_normed = self.norm_k(reshape(self.to_k(hidden), shape))
        query = transpose(self.rope(q_normed, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(self.rope(k_normed, rope_cos, rope_sin), (0, 2, 1, 3))
        value = transpose(reshape(self.to_v(hidden), shape), (0, 2, 1, 3))
        return query, key, value


class H3DenoiserOutputProjection(nn.Module):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.to_out = nn.Linear(
            config.num_attention_heads * config.attention_head_dim, config.hidden_size, bias=False, bits=bits
        )
        self._configure_bindings(config.residual_scale)

    def _configure_bindings(self, residual_scale: float) -> None:
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding(
                    "to_out.0.weight", (TensorTransform.scale(1.0 / residual_scale),)
                ),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.to_out(hidden)


class H3DenoiserFeedForward(nn.Module):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.up = nn.Linear(config.hidden_size, config.ffn_dim, bias=False, bits=bits)
        self.gate = nn.Linear(config.hidden_size, config.ffn_dim, bias=False, bits=bits)
        self.down = nn.Linear(config.ffn_dim, config.hidden_size, bias=False, bits=bits)
        self._configure_bindings(config)

    def _configure_bindings(self, config: DiTConfig) -> None:
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (
                        TensorTransform.narrow(axis=0, start=0, length=config.ffn_dim),
                        TensorTransform.scale(1.0 / config.residual_scale),
                    ),
                ),
                "gate.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=config.ffn_dim, length=config.ffn_dim),),
                ),
                "down.weight": CheckpointBinding("net.2.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(self.up(hidden), silu(self.gate(hidden))))


def _select_modulation(
    selector_cols: tuple[Tensor, ...],
    modulation: Tensor,
    component: int,
    hidden_size: int,
) -> Tensor:
    # modulation: (6, 6, H); selector_cols: 6 tensors of shape (1, S, 1)
    comp_slice = slice_tensor(modulation, 1, component, component + 1)
    value = mul(selector_cols[0], reshape(slice_tensor(comp_slice, 0, 0, 1), (1, 1, hidden_size)))
    for row in range(1, 6):
        term = mul(selector_cols[row], reshape(slice_tensor(comp_slice, 0, row, row + 1), (1, 1, hidden_size)))
        value = add(value, term)
    return value


class H3DenoiserExit(nn.Model):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.hidden_size = config.hidden_size
        self.num_pdd_heads = config.num_pdd_heads
        self.patch_dim = config.patch_dim
        scaled_eps = config.final_norm_eps / (config.residual_scale * config.residual_scale)
        self.norm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.linear = nn.Linear(config.time_embed_dim, 2 * config.hidden_size, bias=True, bits=bits)
        self.pdd_output = nn.Linear(
            config.hidden_size,
            config.num_pdd_heads * config.patch_dim,
            bias=True,
            bits=bits,
        )
        self._configure_bindings(config.num_pdd_heads)

    def _configure_bindings(self, num_pdd_heads: int) -> None:
        weight_sources = tuple(f"pdd_proj_out.{idx}.weight" for idx in range(num_pdd_heads))
        bias_sources = tuple(f"pdd_proj_out.{idx}.bias" for idx in range(num_pdd_heads))
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm_out.norm.weight", absolute=True),
                "linear.weight": CheckpointBinding("norm_out.linear.weight", absolute=True),
                "linear.bias": CheckpointBinding("norm_out.linear.bias", absolute=True),
                "pdd_output.weight": CheckpointBinding(
                    weight_sources, (TensorTransform("concat", (0,)),), absolute=True
                ),
                "pdd_output.bias": CheckpointBinding(bias_sources, (TensorTransform("concat", (0,)),), absolute=True),
            }
        )

    def forward(self, hidden: Tensor, temb: Tensor, adaln_selector: Tensor) -> Tensor:
        modulation = self.linear(silu(temb))
        ts = reduce_sum(reshape(adaln_selector, (self.length, 2, 3)), dim=2)
        ts0 = reshape(slice_tensor(ts, 1, 0, 1), (1, self.length, 1))
        ts1 = reshape(slice_tensor(ts, 1, 1, 2), (1, self.length, 1))
        m0 = reshape(slice_tensor(modulation, 0, 0, 1), (1, 1, 2 * self.hidden_size))
        m1 = reshape(slice_tensor(modulation, 0, 1, 2), (1, 1, 2 * self.hidden_size))
        values = add(mul(ts0, m0), mul(ts1, m1))
        shift = slice_tensor(values, 2, 0, self.hidden_size)
        scale = slice_tensor(values, 2, self.hidden_size, 2 * self.hidden_size)
        normed = add(mul(self.norm(hidden), add(scale, 1.0)), shift)
        return reshape(self.pdd_output(normed), (1, self.length, self.num_pdd_heads, self.patch_dim))


def compose_image_projection(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: DiTConfig,
    *,
    image_tokens: tir.TensorHandle,
    bits: int,
) -> tir.TensorHandle:
    """Register and wire the DiT input patch projection stage."""
    proj_stage = builder.stage(H3ImageProjection(config, bits))
    return graph.call(proj_stage, image_tokens, outputs=1)
