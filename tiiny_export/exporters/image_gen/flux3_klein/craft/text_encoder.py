"""FLUX 3 Qwen3-VL text encoder with 8-layer hidden taps and scaled DiT projection."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    MaskedAdd,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    group_matmul,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.image_gen.flux3_klein.specs import TEXT_LAYERS


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 36
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    projected_dim: int = 3072
    output_layers: tuple[int, ...] = TEXT_LAYERS

    @classmethod
    def from_dict(cls, data: dict) -> TextConfig:
        text_cfg = data.get("text_config", data)
        if text_cfg.get("hidden_act", "silu") != "silu" or text_cfg.get("attention_bias", False):
            raise ValueError("FLUX 3 text encoder requires SiLU and bias-free Qwen3-VL text attention")
        values = {name: text_cfg[name] for name in cls.__dataclass_fields__ if name in text_cfg}
        if "output_layers" in values:
            values["output_layers"] = tuple(int(layer) for layer in values["output_layers"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.head_dim,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.projected_dim,
            )
            <= 0
        ):
            raise ValueError("FLUX 3 text encoder dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("FLUX 3 text encoder requires integral GQA and 64-aligned head_dim")
        if not self.output_layers or list(self.output_layers) != sorted(set(self.output_layers)):
            raise ValueError("output_layers must be strictly increasing")
        if self.output_layers[0] < 1 or self.output_layers[-1] > self.num_hidden_layers:
            raise ValueError("output_layers must lie within 1..num_hidden_layers")


class Flux3TextRopeTranspose(nn.Model):
    def forward(self, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor]:
        # Runtime supplies (1, 1, S, D); tiiny_craft.RoPE consumes (1, S, 1, D).
        return transpose(rope_cos, (0, 2, 1, 3)), transpose(rope_sin, (0, 2, 1, 3))


class Flux3TextAttention(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        query = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = group_matmul(query, key, self.heads // self.kv_heads, precision=HMFP(8, 8))
        probabilities = softmax(MaskedAdd()(scores, attention_mask), dim=-1)
        attended = group_matmul(probabilities, value, self.heads // self.kv_heads, precision=HMFP(8, 8))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class Flux3TextMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Flux3TextLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Flux3TextAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Flux3TextMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cosine, sine, attention_mask))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class Flux3TextTapFirst(nn.Model):
    def __init__(
        self,
        hidden_size: int,
        projected_dim: int,
        *,
        tap_index: int,
        residual_scale: float,
        bits: int,
    ) -> None:
        self._proj_name = f"txt_tap_{tap_index}"
        setattr(self, self._proj_name, nn.Linear(hidden_size, projected_dim, bits=bits, bias=False))
        self.set_checkpoint_bindings(
            {
                f"{self._proj_name}.weight": CheckpointBinding(
                    "txt_in.weight",
                    (
                        TensorTransform.narrow(axis=1, start=tap_index * hidden_size, length=hidden_size),
                        TensorTransform.scale(1.0 / residual_scale),
                    ),
                )
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return getattr(self, self._proj_name)(hidden)


class Flux3TextTapAccumulate(nn.Model):
    def __init__(
        self,
        hidden_size: int,
        projected_dim: int,
        *,
        tap_index: int,
        residual_scale: float,
        bits: int,
    ) -> None:
        self._proj_name = f"txt_tap_{tap_index}"
        setattr(self, self._proj_name, nn.Linear(hidden_size, projected_dim, bits=bits, bias=False))
        self.set_checkpoint_bindings(
            {
                f"{self._proj_name}.weight": CheckpointBinding(
                    "txt_in.weight",
                    (
                        TensorTransform.narrow(axis=1, start=tap_index * hidden_size, length=hidden_size),
                        TensorTransform.scale(1.0 / residual_scale),
                    ),
                )
            }
        )

    def forward(self, hidden: Tensor, accumulator: Tensor) -> Tensor:
        return add(accumulator, getattr(self, self._proj_name)(hidden))
