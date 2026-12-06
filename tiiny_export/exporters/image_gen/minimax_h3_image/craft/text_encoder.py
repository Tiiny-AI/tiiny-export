"""MiniMax H3 Image merged text conditioner: 50L Qwen3-VL + deepstack + context_embedder + 2L refiner."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    FlashAttention,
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


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_export_layers: int = 50
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    # Conditioning (context_embedder + 2-layer TokenRefiner) from transformer/config.json:
    dit_hidden_size: int = 5376
    refiner_heads: int = 56
    refiner_head_dim: int = 128
    refiner_ffn_dim: int = 14336
    num_refiner_layers: int = 2
    refiner_eps: float = 1e-5

    @classmethod
    def from_dicts(cls, text_data: dict, transformer_data: dict | None = None) -> TextConfig:
        text_cfg = text_data.get("text_config", text_data)
        if text_cfg.get("hidden_act", "silu") != "silu" or text_cfg.get("attention_bias", False):
            raise ValueError("MiniMax H3 Image text encoder requires SiLU and bias-free Qwen3-VL attention")
        values: dict = {}
        for field in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "vocab_size",
        ):
            if field in text_cfg:
                values[field] = text_cfg[field]
        if "num_export_layers" in text_cfg:
            values["num_export_layers"] = int(text_cfg["num_export_layers"])
        elif "num_hidden_layers" in text_cfg and int(text_cfg["num_hidden_layers"]) < 50:
            values["num_export_layers"] = int(text_cfg["num_hidden_layers"])
        if transformer_data:
            if "hidden_size" in transformer_data:
                values["dit_hidden_size"] = int(transformer_data["hidden_size"])
            if "num_attention_heads" in transformer_data:
                values["refiner_heads"] = int(transformer_data["num_attention_heads"])
            if "attention_head_dim" in transformer_data:
                values["refiner_head_dim"] = int(transformer_data["attention_head_dim"])
            if "ffn_dim" in transformer_data:
                values["refiner_ffn_dim"] = int(transformer_data["ffn_dim"])
            if "num_refiner_layers" in transformer_data:
                values["num_refiner_layers"] = int(transformer_data["num_refiner_layers"])
            if "qk_norm_eps" in transformer_data:
                values["refiner_eps"] = float(transformer_data["qk_norm_eps"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.num_export_layers,
                self.dit_hidden_size,
                self.refiner_heads,
                self.refiner_head_dim,
                self.refiner_ffn_dim,
                self.num_refiner_layers,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image text encoder dimensions and layer counts must be positive")
        if self.num_export_layers < 3:
            raise ValueError("MiniMax H3 Image text encoder requires at least 3 layers for deepstack injection")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("MiniMax H3 Image text encoder requires integral GQA and 64-aligned head_dim")
        if self.refiner_head_dim % 64:
            raise ValueError("MiniMax H3 Image token refiner requires 64-aligned head_dim")


class H3TextRopeTranspose(nn.Model):
    def forward(self, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor]:
        # Runtime supplies (1, 1, S, D); tiiny_craft.RoPE consumes (1, S, 1, D).
        return transpose(rope_cos, (0, 2, 1, 3)), transpose(rope_sin, (0, 2, 1, 3))


class H3TextQKV(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        return (
            transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)),
            transpose(RoPE()(key, cosine, sine), (0, 2, 1, 3)),
            value,
        )


class H3TextAttention(H3TextQKV):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        super().__init__(config, length, bits)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        query, key, value = super().forward(hidden, cosine, sine)
        query = mul(query, self.width**-0.5)
        scores = group_matmul(query, transpose(key, (0, 1, 3, 2)), self.heads // self.kv_heads, precision=HMFP(8, 8))
        probabilities = softmax(MaskedAdd()(scores, attention_mask), dim=-1)
        context = group_matmul(probabilities, value, self.heads // self.kv_heads, precision=HMFP(8, 8))
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        return self.o_proj(merged)


class H3TextMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class H3TextLayer(nn.Model):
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
        self.self_attn = H3TextAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = H3TextMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cosine, sine, attention_mask))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class H3TextLayerWithDeepstack(nn.Model):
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
        self.self_attn = H3TextAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = H3TextMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(
        self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor, deepstack: Tensor
    ) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cosine, sine, attention_mask))
        hidden = add(hidden, self.mlp(self.post_attention_layernorm(hidden)))
        return add(hidden, deepstack)


class H3ContextEmbedder(nn.Model):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.context_embedder = nn.Linear(config.hidden_size, config.dit_hidden_size, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "context_embedder.weight": CheckpointBinding("context_embedder.weight", absolute=True),
                "context_embedder.bias": CheckpointBinding("context_embedder.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.context_embedder(hidden)


class H3RefinerQKV(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.refiner_heads
        self.width = config.refiner_head_dim
        inner = self.heads * self.width
        self.to_q = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.to_k = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.to_v = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.norm_q = nn.RMSNorm(self.width, eps=config.refiner_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=config.refiner_eps)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = transpose(
            self.norm_q(reshape(self.to_q(hidden), (1, self.length, self.heads, self.width))), (0, 2, 1, 3)
        )
        key = transpose(self.norm_k(reshape(self.to_k(hidden), (1, self.length, self.heads, self.width))), (0, 2, 1, 3))
        value = transpose(reshape(self.to_v(hidden), (1, self.length, self.heads, self.width)), (0, 2, 1, 3))
        return query, key, value


class H3RefinerAttention(H3RefinerQKV):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        super().__init__(config, length, bits)
        self.to_out = nn.Linear(self.heads * self.width, config.dit_hidden_size, bias=False, bits=bits)
        self.attention = FlashAttention(self.heads, is_causal=False, scale=self.width**-0.5)
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, hidden: Tensor, conditioning_mask: Tensor) -> Tensor:
        query, key, value = super().forward(hidden)
        attended = self.attention(query, key, value, mask=conditioning_mask)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        return self.to_out(merged)


class H3RefinerFeedForward(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.up = nn.Linear(config.dit_hidden_size, config.refiner_ffn_dim, bias=False, bits=bits)
        self.gate = nn.Linear(config.dit_hidden_size, config.refiner_ffn_dim, bias=False, bits=bits)
        self.down = nn.Linear(config.refiner_ffn_dim, config.dit_hidden_size, bias=False, bits=bits)
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=0, length=config.refiner_ffn_dim),),
                ),
                "gate.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=config.refiner_ffn_dim, length=config.refiner_ffn_dim),),
                ),
                "down.weight": CheckpointBinding("net.2.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(self.up(hidden), silu(self.gate(hidden))))


class H3RefinerBlock(nn.Model):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.norm1 = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self.attn = H3RefinerAttention(config, length, bits)
        self.norm2 = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self.ff = H3RefinerFeedForward(config, bits)

    def forward(self, hidden: Tensor, conditioning_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), conditioning_mask))
        return add(hidden, self.ff(self.norm2(hidden)))


class H3RefinerFinalNorm(nn.Model):
    def __init__(self, config: TextConfig) -> None:
        self.final_norm = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self.set_checkpoint_bindings(
            {"final_norm.weight": CheckpointBinding("token_refiner.final_norm.weight", absolute=True)}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_norm(hidden)
