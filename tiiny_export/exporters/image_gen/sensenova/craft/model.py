"""SenseNova U1 / U1.5 8B-MoT Craft graphs (text prefill/decode, condition prefill, image MoT core/denoiser)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import tiiny_ir as tir
import torch

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    KVCache,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    gather,
    gelu,
    mul,
    nn,
    reshape,
    silu,
    sub,
    transpose,
)
from tiiny_export.exporters.image_gen.sensenova.craft.graph import ComponentGraph, GraphBuilder


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class SenseNovaModelConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    rope_theta: float = 5_000_000.0
    rope_theta_hw: float = 10_000.0
    max_position_embeddings_hw: int = 10000
    patch_size: int = 16
    merge_size: int = 2
    frequency_embedding_size: int = 256
    use_pixel_head: bool = True

    @property
    def output_patch_dim(self) -> int:
        return 3 * (self.patch_size * self.merge_size) ** 2

    @classmethod
    def from_dict(cls, config: dict) -> SenseNovaModelConfig:
        llm = config.get("llm_config", config)
        values = {name: llm[name] for name in cls.__dataclass_fields__ if name in llm}
        if "patch_size" in config:
            values["patch_size"] = int(config["patch_size"])
        if "downsample_ratio" in config:
            values["merge_size"] = int(round(1.0 / float(config["downsample_ratio"])))
        if "use_pixel_head" in config:
            values["use_pixel_head"] = bool(config["use_pixel_head"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
            <= 0
        ):
            raise ValueError("SenseNova dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 128:
            raise ValueError("SenseNova requires integral GQA and head_dim divisible by 128")
        if self.num_hidden_layers < 2:
            raise ValueError("SenseNova requires at least 2 transformer layers")


def _spatial_permutation(branch_dim: int) -> tuple[int, ...]:
    half = branch_dim // 4
    quarter = branch_dim // 2
    return tuple(
        list(range(half))
        + list(range(quarter, quarter + half))
        + list(range(half, quarter))
        + list(range(quarter + half, branch_dim))
    )


def _split_head_bindings(
    *,
    source_proj: str,
    source_norm_hw: str,
    target_t: str,
    target_hw: str,
    target_norm_hw: str,
    num_heads: int,
    head_dim: int,
    hidden_size: int,
) -> dict[str, CheckpointBinding]:
    branch_dim = head_dim // 2
    perm = _spatial_permutation(branch_dim)
    return {
        f"{target_t}.weight": CheckpointBinding(
            f"{source_proj}.weight",
            (
                TensorTransform("reshape", (num_heads, head_dim, hidden_size)),
                TensorTransform.narrow(axis=1, start=0, length=branch_dim),
                TensorTransform("reshape", (num_heads * branch_dim, hidden_size)),
            ),
        ),
        f"{target_hw}.weight": CheckpointBinding(
            f"{source_proj}.weight",
            (
                TensorTransform("reshape", (num_heads, head_dim, hidden_size)),
                TensorTransform.narrow(axis=1, start=branch_dim, length=branch_dim),
                TensorTransform.take(axis=1, indices=perm),
                TensorTransform("reshape", (num_heads * branch_dim, hidden_size)),
            ),
        ),
        f"{target_norm_hw}.weight": CheckpointBinding(
            f"{source_norm_hw}.weight",
            (TensorTransform.take(axis=0, indices=perm),),
        ),
    }


def build_rotary_embeddings(
    config: SenseNovaModelConfig,
    *,
    max_sequence_length: int,
) -> dict[str, torch.Tensor]:
    """Reproduce SenseNova's FP16 temporal and spatial rotary caches from config."""
    def _build_cache(head_dim: int, theta: float, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        doubled = head_dim * 2
        inv_freq_full = 1.0 / (theta ** (torch.arange(0, doubled, 2, dtype=torch.float32) / doubled))
        inv_freq = inv_freq_full[::2].contiguous()
        positions = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(torch.float16).unsqueeze(0).unsqueeze(0).contiguous()
        sin = emb.sin().to(torch.float16).unsqueeze(0).unsqueeze(0).contiguous()
        return cos, sin

    cos_t, sin_t = _build_cache(config.head_dim // 2, config.rope_theta, max_sequence_length)
    cos_hw, sin_hw = _build_cache(
        config.head_dim // 4,
        config.rope_theta_hw,
        config.max_position_embeddings_hw,
    )
    return {
        "cos_embedding": cos_t,
        "sin_embedding": sin_t,
        "cos_embedding_hw": cos_hw,
        "sin_embedding_hw": sin_hw,
    }


class SenseNovaTextAttention(nn.Module):
    """Text-branch causal attention (RoPE on temporal half, unrotated spatial half, write-back KV cache)."""

    def __init__(self, config: SenseNovaModelConfig, *, sequence_length: int, cache_capacity: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.cache_capacity = cache_capacity
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.branch_dim = config.head_dim // 2

        self.q_proj_t = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.q_proj_hw = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_t = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_hw = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.q_norm_hw = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_hw = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.kv_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.kv_heads,
            is_causal=True,
        )

        bindings = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj",
                source_norm_hw="q_norm_hw",
                target_t="q_proj_t",
                target_hw="q_proj_hw",
                target_norm_hw="q_norm_hw",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        bindings.update(
            _split_head_bindings(
                source_proj="k_proj",
                source_norm_hw="k_norm_hw",
                target_t="k_proj_t",
                target_hw="k_proj_hw",
                target_norm_hw="k_norm_hw",
                num_heads=self.kv_heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        self.set_checkpoint_bindings(bindings)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, kvh, hd, bd = self.sequence_length, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        q_t = transpose(self.q_norm(reshape(self.q_proj_t(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        q_hw = transpose(self.q_norm_hw(reshape(self.q_proj_hw(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        k_t = transpose(self.k_norm(reshape(self.k_proj_t(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        k_hw = transpose(self.k_norm_hw(reshape(self.k_proj_hw(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))

        rope = RoPE()
        q = concat((rope(q_t, cos, sin), q_hw), dim=-1)
        k = concat((rope(k_t, cos, sin), k_hw), dim=-1)

        k_full = self.kv_cache(k, ports.key, valid_length=past_seq_length, current_length=current_input_length)
        v_full = self.kv_cache(v, ports.value, valid_length=past_seq_length, current_length=current_input_length)

        attended = self.attention(
            q, k_full, v_full, past_seq_length=past_seq_length, current_input_length=current_input_length
        )
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd)))


class SenseNovaConditionAttention(nn.Module):
    """Reference-image condition prefill attention (packed 2*S temporal+spatial RoPE, explicit mask, write-back KV)."""

    def __init__(self, config: SenseNovaModelConfig, *, sequence_length: int, cache_capacity: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.cache_capacity = cache_capacity
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.branch_dim = config.head_dim // 2

        self.q_proj_t = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.q_proj_hw = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_t = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_hw = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.q_norm_hw = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_hw = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.kv_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.kv_heads,
            is_causal=False,
        )

        bindings = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj",
                source_norm_hw="q_norm_hw",
                target_t="q_proj_t",
                target_hw="q_proj_hw",
                target_norm_hw="q_norm_hw",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        bindings.update(
            _split_head_bindings(
                source_proj="k_proj",
                source_norm_hw="k_norm_hw",
                target_t="k_proj_t",
                target_hw="k_proj_hw",
                target_norm_hw="k_norm_hw",
                num_heads=self.kv_heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        self.set_checkpoint_bindings(bindings)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, kvh, hd, bd = self.sequence_length, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        q_t = transpose(self.q_norm(reshape(self.q_proj_t(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        q_hw = transpose(self.q_norm_hw(reshape(self.q_proj_hw(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        k_t = transpose(self.k_norm(reshape(self.k_proj_t(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        k_hw = transpose(self.k_norm_hw(reshape(self.k_proj_hw(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))

        rope = RoPE()
        q_packed = reshape(concat((q_t, q_hw), dim=-1), (1, h, 2 * s, bd))
        k_packed = reshape(concat((k_t, k_hw), dim=-1), (1, kvh, 2 * s, bd))
        q = reshape(rope(q_packed, rope_cos, rope_sin), (1, h, s, hd))
        k = reshape(rope(k_packed, rope_cos, rope_sin), (1, kvh, s, hd))

        k_full = self.kv_cache(k, ports.key, valid_length=past_seq_length, current_length=current_input_length)
        v_full = self.kv_cache(v, ports.value, valid_length=past_seq_length, current_length=current_input_length)

        attended = self.attention(
            q,
            k_full,
            v_full,
            mask=attention_mask,
            past_seq_length=past_seq_length,
            current_input_length=current_input_length,
        )
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd)))


class SenseNovaMotGenAttention(nn.Module):
    """Image-generation MoT branch attention (packed 2*I RoPE, read-only KV cache concat, explicit mask)."""

    def __init__(self, config: SenseNovaModelConfig, *, sequence_length: int, cache_capacity: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.total_kv_length = cache_capacity + sequence_length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.branch_dim = config.head_dim // 2

        self.q_proj_t_mot_gen = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.q_proj_hw_mot_gen = nn.Linear(config.hidden_size, self.heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_t_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.k_proj_hw_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.branch_dim, bits=bits, bias=False)
        self.v_proj_mot_gen = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj_mot_gen = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.q_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.k_norm_hw_mot_gen = nn.RMSNorm(self.branch_dim, eps=config.rms_norm_eps)
        self.kv_cache = KVCache(axis=2, need_align=True, write_back=False)
        self.attention = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.kv_heads,
            is_causal=False,
        )

        bindings = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj_mot_gen",
                source_norm_hw="q_norm_hw_mot_gen",
                target_t="q_proj_t_mot_gen",
                target_hw="q_proj_hw_mot_gen",
                target_norm_hw="q_norm_hw_mot_gen",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        bindings.update(
            _split_head_bindings(
                source_proj="k_proj_mot_gen",
                source_norm_hw="k_norm_hw_mot_gen",
                target_t="k_proj_t_mot_gen",
                target_hw="k_proj_hw_mot_gen",
                target_norm_hw="k_norm_hw_mot_gen",
                num_heads=self.kv_heads,
                head_dim=self.head_dim,
                hidden_size=config.hidden_size,
            )
        )
        self.set_checkpoint_bindings(bindings)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, kvh, hd, bd = self.sequence_length, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        q_t = transpose(self.q_norm_mot_gen(reshape(self.q_proj_t_mot_gen(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        q_hw = transpose(self.q_norm_hw_mot_gen(reshape(self.q_proj_hw_mot_gen(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        k_t = transpose(self.k_norm_mot_gen(reshape(self.k_proj_t_mot_gen(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        k_hw = transpose(self.k_norm_hw_mot_gen(reshape(self.k_proj_hw_mot_gen(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj_mot_gen(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))

        rope = RoPE()
        q_packed = reshape(concat((q_t, q_hw), dim=-1), (1, h, 2 * s, bd))
        k_packed = reshape(concat((k_t, k_hw), dim=-1), (1, kvh, 2 * s, bd))
        q = reshape(rope(q_packed, rope_cos, rope_sin), (1, h, s, hd))
        k = reshape(rope(k_packed, rope_cos, rope_sin), (1, kvh, s, hd))

        k_full = self.kv_cache(k, ports.key, valid_length=past_seq_length, current_length=current_input_length)
        v_full = self.kv_cache(v, ports.value, valid_length=past_seq_length, current_length=current_input_length)

        attended = self.attention(q, k_full, v_full, mask=attention_mask)
        return self.o_proj_mot_gen(reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd)))


class SenseNovaMLP(nn.Module):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class SenseNovaTextLayer(nn.Model):
    def __init__(
        self,
        config: SenseNovaModelConfig,
        *,
        sequence_length: int,
        cache_capacity: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
        gather_last_token: bool = False,
    ) -> None:
        self.gather_last_token = gather_last_token
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SenseNovaTextAttention(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SenseNovaMLP(config, bits=bits if ffn_bits is None else ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        hidden = add(
            hidden,
            self.self_attn(self.input_layernorm(hidden), cos, sin, past_seq_length, current_input_length, ports),
        )
        if self.gather_last_token:
            hidden = gather(hidden, sub(current_input_length, 1), dim=1)
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class SenseNovaConditionLayer(nn.Model):
    def __init__(
        self,
        config: SenseNovaModelConfig,
        *,
        sequence_length: int,
        cache_capacity: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
        gather_last_token: bool = False,
    ) -> None:
        self.gather_last_token = gather_last_token
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SenseNovaConditionAttention(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SenseNovaMLP(config, bits=bits if ffn_bits is None else ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        hidden = add(
            hidden,
            self.self_attn(
                self.input_layernorm(hidden),
                rope_cos,
                rope_sin,
                attention_mask,
                past_seq_length,
                current_input_length,
                ports,
            ),
        )
        if self.gather_last_token:
            hidden = gather(hidden, sub(current_input_length, 1), dim=1)
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class SenseNovaTextHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("language_model.model.norm.weight"),
                "lm_head.weight": CheckpointBinding("language_model.lm_head.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))


class SenseNovaImageEntry(nn.Model):
    """Project timestep + noise_scale embeddings and add them onto image_embeds."""

    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.hidden_size = config.hidden_size
        self.timestep_embedder = nn.Module()
        self.timestep_embedder.mlp = nn.Module()
        setattr(
            self.timestep_embedder.mlp,
            "0",
            nn.Linear(config.frequency_embedding_size, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.timestep_embedder.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )
        self.noise_scale_embedder = nn.Module()
        self.noise_scale_embedder.mlp = nn.Module()
        setattr(
            self.noise_scale_embedder.mlp,
            "0",
            nn.Linear(config.frequency_embedding_size, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.noise_scale_embedder.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )

    def forward(self, image_embeds: Tensor, timestep_embeds: Tensor, noise_scale_embeds: Tensor) -> Tensor:
        t0 = getattr(self.timestep_embedder.mlp, "0")
        t2 = getattr(self.timestep_embedder.mlp, "2")
        n0 = getattr(self.noise_scale_embedder.mlp, "0")
        n2 = getattr(self.noise_scale_embedder.mlp, "2")
        t_emb = reshape(t2(silu(t0(timestep_embeds))), (1, 1, self.hidden_size))
        n_emb = reshape(n2(silu(n0(noise_scale_embeds))), (1, 1, self.hidden_size))
        return add(add(image_embeds, t_emb), n_emb)


class SenseNovaMotGenLayer(nn.Model):
    def __init__(
        self,
        config: SenseNovaModelConfig,
        *,
        sequence_length: int,
        cache_capacity: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SenseNovaMotGenAttention(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.post_attention_layernorm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp_mot_gen = SenseNovaMLP(config, bits=bits if ffn_bits is None else ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        hidden = add(
            hidden,
            self.self_attn(
                self.input_layernorm_mot_gen(hidden),
                rope_cos,
                rope_sin,
                attention_mask,
                past_seq_length,
                current_input_length,
                ports,
            ),
        )
        return add(hidden, self.mlp_mot_gen(self.post_attention_layernorm_mot_gen(hidden)))


class SenseNovaImageCoreHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig) -> None:
        self.norm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.set_checkpoint_bindings(
            {"norm_mot_gen.weight": CheckpointBinding("language_model.model.norm_mot_gen.weight")}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm_mot_gen(hidden)


class SenseNovaDenoiserHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.norm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fm_head = nn.Module()
        setattr(self.fm_head, "0", nn.Linear(config.hidden_size, 4096, bits=bits, bias=True))
        setattr(self.fm_head, "2", nn.Linear(4096, config.output_patch_dim, bits=bits, bias=True))
        self.set_checkpoint_bindings(
            {
                "norm_mot_gen.weight": CheckpointBinding("language_model.model.norm_mot_gen.weight"),
                "fm_head.0.weight": CheckpointBinding("fm_modules.fm_head.0.weight"),
                "fm_head.0.bias": CheckpointBinding("fm_modules.fm_head.0.bias"),
                "fm_head.2.weight": CheckpointBinding("fm_modules.fm_head.2.weight"),
                "fm_head.2.bias": CheckpointBinding("fm_modules.fm_head.2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        h = self.norm_mot_gen(hidden)
        fc1 = getattr(self.fm_head, "0")
        fc2 = getattr(self.fm_head, "2")
        return fc2(gelu(fc1(h)))


def build_text_llm(
    config: SenseNovaModelConfig,
    *,
    component: str,
    sequence_length: int,
    cache_capacity: int = 12288,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or cache_capacity < sequence_length:
        raise ValueError("text sequence_length must be positive and within cache_capacity")
    builder = GraphBuilder(bits)
    cache_spec = tir.TensorSpec((1, config.num_key_value_heads, cache_capacity, config.head_dim))
    cache_ports = CachePorts(cache_spec, cache_spec)

    gather_last = sequence_length > 1
    if gather_last:
        prefix_layers = builder.stage(
            SenseNovaTextLayer(
                config,
                sequence_length=sequence_length,
                cache_capacity=cache_capacity,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                gather_last_token=False,
            ),
            "language_model.model.layers",
            indices=range(config.num_hidden_layers - 1),
            layer_ports=cache_ports,
        )
        last_layer = builder.stage(
            SenseNovaTextLayer(
                config,
                sequence_length=sequence_length,
                cache_capacity=cache_capacity,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                gather_last_token=True,
            ),
            "language_model.model.layers",
            indices=(config.num_hidden_layers - 1,),
            layer_ports=cache_ports,
        )
    else:
        all_layers = builder.stage(
            SenseNovaTextLayer(
                config,
                sequence_length=sequence_length,
                cache_capacity=cache_capacity,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                gather_last_token=False,
            ),
            "language_model.model.layers",
            indices=range(config.num_hidden_layers),
            layer_ports=cache_ports,
        )
    head = builder.stage(SenseNovaTextHead(config, bits=bits))

    inputs = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "cos_emb": tir.TensorSpec((1, 1, sequence_length, config.head_dim // 2)),
        "sin_emb": tir.TensorSpec((1, 1, sequence_length, config.head_dim // 2)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    graph = tir.GraphBuilder(inputs)
    h, cos_emb, sin_emb, past_seq_length, current_input_length = graph.inputs
    if gather_last:
        with graph.loop(config.num_hidden_layers - 1):
            h = graph.call(prefix_layers, h, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=(h,))
        h = graph.call(last_layer, h, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=1)
    else:
        with graph.loop(config.num_hidden_layers):
            h = graph.call(all_layers, h, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=(h,))
    logits = graph.call(head, h, outputs=1)
    program = graph.build({"logits": logits})
    return builder.finish(
        f"{component}_{cache_capacity}_{sequence_length}",
        component,
        program,
        inputs,
        {"logits": tir.TensorSpec((1, 1, config.vocab_size))},
    )


def build_image_condition_prefill(
    config: SenseNovaModelConfig,
    *,
    sequence_length: int = 1024,
    cache_capacity: int = 12288,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or cache_capacity < sequence_length:
        raise ValueError("condition sequence_length must be positive and within cache_capacity")
    builder = GraphBuilder(bits)
    cache_spec = tir.TensorSpec((1, config.num_key_value_heads, cache_capacity, config.head_dim))
    cache_ports = CachePorts(cache_spec, cache_spec)

    prefix_layers = builder.stage(
        SenseNovaConditionLayer(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            gather_last_token=False,
        ),
        "language_model.model.layers",
        indices=range(config.num_hidden_layers - 1),
        layer_ports=cache_ports,
    )
    last_layer = builder.stage(
        SenseNovaConditionLayer(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            gather_last_token=True,
        ),
        "language_model.model.layers",
        indices=(config.num_hidden_layers - 1,),
        layer_ports=cache_ports,
    )
    head = builder.stage(SenseNovaTextHead(config, bits=bits))

    inputs = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "rope_cos": tir.TensorSpec((1, 1, 2 * sequence_length, config.head_dim // 2)),
        "rope_sin": tir.TensorSpec((1, 1, 2 * sequence_length, config.head_dim // 2)),
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    graph = tir.GraphBuilder(inputs)
    h, rope_cos, rope_sin, attention_mask, past_seq_length, current_input_length = graph.inputs
    with graph.loop(config.num_hidden_layers - 1):
        h = graph.call(
            prefix_layers, h, rope_cos, rope_sin, attention_mask, past_seq_length, current_input_length, outputs=(h,)
        )
    h = graph.call(
        last_layer, h, rope_cos, rope_sin, attention_mask, past_seq_length, current_input_length, outputs=1
    )
    logits = graph.call(head, h, outputs=1)
    program = graph.build({"logits": logits})
    return builder.finish(
        f"image_condition_prefill_{cache_capacity}_{sequence_length}",
        "image_condition_prefill",
        program,
        inputs,
        {"logits": tir.TensorSpec((1, 1, config.vocab_size))},
    )


def build_image_llm(
    config: SenseNovaModelConfig,
    *,
    component: str,
    image_token_capacity: int,
    cache_capacity: int = 12288,
    export_core: bool = True,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if image_token_capacity <= 0 or cache_capacity <= 0:
        raise ValueError("image_token_capacity and cache_capacity must be positive")
    total_width = cache_capacity + image_token_capacity
    builder = GraphBuilder(bits)
    cache_spec = tir.TensorSpec((1, config.num_key_value_heads, cache_capacity, config.head_dim))
    cache_ports = CachePorts(cache_spec, cache_spec)

    entry = builder.stage(SenseNovaImageEntry(config, bits=bits), "fm_modules")
    layers = builder.stage(
        SenseNovaMotGenLayer(
            config,
            sequence_length=image_token_capacity,
            cache_capacity=cache_capacity,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "language_model.model.layers",
        indices=range(config.num_hidden_layers),
        layer_ports=cache_ports,
    )
    head = builder.stage(
        SenseNovaImageCoreHead(config) if export_core else SenseNovaDenoiserHead(config, bits=bits)
    )

    inputs = {
        "image_embeds": tir.TensorSpec((1, image_token_capacity, config.hidden_size)),
        "timestep_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "noise_scale_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "rope_cos": tir.TensorSpec((1, 1, 2 * image_token_capacity, config.head_dim // 2)),
        "rope_sin": tir.TensorSpec((1, 1, 2 * image_token_capacity, config.head_dim // 2)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_width)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    graph = tir.GraphBuilder(inputs)
    (
        image_embeds,
        timestep_embeds,
        noise_scale_embeds,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
    ) = graph.inputs
    h = graph.call(entry, image_embeds, timestep_embeds, noise_scale_embeds, outputs=1)
    with graph.loop(config.num_hidden_layers):
        h = graph.call(
            layers, h, rope_cos, rope_sin, attention_mask, past_seq_length, current_input_length, outputs=(h,)
        )
    out = graph.call(head, h, outputs=1)
    out_name = "hidden_states" if export_core else "x_pred"
    out_dim = config.hidden_size if export_core else config.output_patch_dim
    program = graph.build({out_name: out})
    return builder.finish(
        f"{component}_{image_token_capacity}_cacheconcat",
        component,
        program,
        inputs,
        {out_name: tir.TensorSpec((1, image_token_capacity, out_dim))},
    )
