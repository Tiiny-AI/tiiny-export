"""SenseNova U1 / U1.5 8B-MoT Craft layers, rotary tables, and prefix graph composers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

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
from tiiny_export.exporters.common.craft.graph import GraphBuilder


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
    def from_dict(cls, config: dict[str, Any]) -> SenseNovaModelConfig:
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


def cache_ports(config: SenseNovaModelConfig, capacity: int) -> CachePorts[tir.TensorSpec]:
    spec = tir.TensorSpec((1, config.num_key_value_heads, capacity, config.head_dim))
    return CachePorts(spec, spec)


def compute_rotary_embeddings(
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


class _SplitRoPEAttentionBase(nn.Module):
    """Shared split temporal/spatial QKV projections, RMSNorms, bindings, and write-back KV cache."""

    def __init__(
        self,
        config: SenseNovaModelConfig,
        *,
        sequence_length: int,
        cache_capacity: int,
        bits: int,
        is_causal: bool,
    ) -> None:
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
        self.rope = RoPE()
        self.kv_cache = KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.kv_heads,
            is_causal=is_causal,
        )
        self._configure_bindings(config.hidden_size)

    def _configure_bindings(self, hidden_size: int) -> None:
        bindings: dict[str, CheckpointBinding] = {}
        bindings.update(
            _split_head_bindings(
                source_proj="q_proj",
                source_norm_hw="q_norm_hw",
                target_t="q_proj_t",
                target_hw="q_proj_hw",
                target_norm_hw="q_norm_hw",
                num_heads=self.heads,
                head_dim=self.head_dim,
                hidden_size=hidden_size,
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
                hidden_size=hidden_size,
            )
        )
        self.set_checkpoint_bindings(bindings)

    def _project_qkv(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        s, h, kvh, hd, bd = self.sequence_length, self.heads, self.kv_heads, self.head_dim, self.branch_dim
        q_t = transpose(self.q_norm(reshape(self.q_proj_t(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        q_hw = transpose(self.q_norm_hw(reshape(self.q_proj_hw(hidden), (1, s, h, bd))), (0, 2, 1, 3))
        k_t = transpose(self.k_norm(reshape(self.k_proj_t(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        k_hw = transpose(self.k_norm_hw(reshape(self.k_proj_hw(hidden), (1, s, kvh, bd))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))
        return q_t, q_hw, k_t, k_hw, v


class SenseNovaTextAttention(_SplitRoPEAttentionBase):
    """Text-branch causal attention (RoPE on temporal half, unrotated spatial half, write-back KV cache)."""

    def __init__(self, config: SenseNovaModelConfig, *, sequence_length: int, cache_capacity: int, bits: int) -> None:
        super().__init__(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits,
            is_causal=True,
        )

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        past_seq_length: Tensor,
        current_input_length: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        s, h, hd = self.sequence_length, self.heads, self.head_dim
        q_t, q_hw, k_t, k_hw, v = self._project_qkv(hidden)

        q = concat((self.rope(q_t, cos, sin), q_hw), dim=-1)
        k = concat((self.rope(k_t, cos, sin), k_hw), dim=-1)

        k_full = self.kv_cache(k, ports.key, valid_length=past_seq_length, current_length=current_input_length)
        v_full = self.kv_cache(v, ports.value, valid_length=past_seq_length, current_length=current_input_length)

        attended = self.attention(
            q, k_full, v_full, past_seq_length=past_seq_length, current_input_length=current_input_length
        )
        context = reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd))
        return self.o_proj(context)


class SenseNovaConditionAttention(_SplitRoPEAttentionBase):
    """Reference-image condition prefill attention (packed 2*S temporal+spatial RoPE, explicit mask, write-back KV)."""

    def __init__(self, config: SenseNovaModelConfig, *, sequence_length: int, cache_capacity: int, bits: int) -> None:
        super().__init__(
            config,
            sequence_length=sequence_length,
            cache_capacity=cache_capacity,
            bits=bits,
            is_causal=False,
        )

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
        q_t, q_hw, k_t, k_hw, v = self._project_qkv(hidden)

        q_packed = reshape(concat((q_t, q_hw), dim=-1), (1, h, 2 * s, bd))
        k_packed = reshape(concat((k_t, k_hw), dim=-1), (1, kvh, 2 * s, bd))
        q = reshape(self.rope(q_packed, rope_cos, rope_sin), (1, h, s, hd))
        k = reshape(self.rope(k_packed, rope_cos, rope_sin), (1, kvh, s, hd))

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
        context = reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd))
        return self.o_proj(context)


class SenseNovaMLP(nn.Module):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = silu(self.gate_proj(hidden))
        projected = self.up_proj(hidden)
        return self.down_proj(mul(gated, projected))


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
        attended = self.self_attn(
            self.input_layernorm(hidden), cos, sin, past_seq_length, current_input_length, ports
        )
        hidden = add(hidden, attended)
        if self.gather_last_token:
            hidden = gather(hidden, sub(current_input_length, 1), dim=1)
        mlp_out = self.mlp(self.post_attention_layernorm(hidden))
        return add(hidden, mlp_out)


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
        attended = self.self_attn(
            self.input_layernorm(hidden),
            rope_cos,
            rope_sin,
            attention_mask,
            past_seq_length,
            current_input_length,
            ports,
        )
        hidden = add(hidden, attended)
        if self.gather_last_token:
            hidden = gather(hidden, sub(current_input_length, 1), dim=1)
        mlp_out = self.mlp(self.post_attention_layernorm(hidden))
        return add(hidden, mlp_out)


class SenseNovaTextHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("language_model.model.norm.weight"),
                "lm_head.weight": CheckpointBinding("language_model.lm_head.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))


class SenseNovaImageCoreHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig) -> None:
        self.norm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {"norm_mot_gen.weight": CheckpointBinding("language_model.model.norm_mot_gen.weight")}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm_mot_gen(hidden)


class DenoiserHeadMLP(nn.Module):
    def __init__(self, hidden_size: int, output_patch_dim: int, *, bits: int) -> None:
        self.fc1 = nn.Linear(hidden_size, 4096, bits=bits, bias=True)
        self.fc2 = nn.Linear(4096, output_patch_dim, bits=bits, bias=True)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "fc1.weight": CheckpointBinding("0.weight"),
                "fc1.bias": CheckpointBinding("0.bias"),
                "fc2.weight": CheckpointBinding("2.weight"),
                "fc2.bias": CheckpointBinding("2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(gelu(self.fc1(hidden)))


class SenseNovaDenoiserHead(nn.Model):
    def __init__(self, config: SenseNovaModelConfig, *, bits: int) -> None:
        self.norm_mot_gen = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fm_head = DenoiserHeadMLP(config.hidden_size, config.output_patch_dim, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "norm_mot_gen.weight": CheckpointBinding("language_model.model.norm_mot_gen.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fm_head(self.norm_mot_gen(hidden))


def compose_text_llm(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: SenseNovaModelConfig,
    *,
    inputs_embeds: tir.TensorHandle,
    cos_emb: tir.TensorHandle,
    sin_emb: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    sequence_length: int,
    cache_capacity: int,
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Register stages and wire the causal SenseNova text prefill/decode loop."""
    ports = cache_ports(config, cache_capacity)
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
            layer_ports=ports,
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
            layer_ports=ports,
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
            layer_ports=ports,
        )
    head = builder.stage(SenseNovaTextHead(config, bits=bits))

    hidden = inputs_embeds
    if gather_last:
        with graph.loop(config.num_hidden_layers - 1):
            hidden = graph.call(
                prefix_layers, hidden, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=(hidden,)
            )
        hidden = graph.call(
            last_layer, hidden, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=1
        )
    else:
        with graph.loop(config.num_hidden_layers):
            hidden = graph.call(
                all_layers, hidden, cos_emb, sin_emb, past_seq_length, current_input_length, outputs=(hidden,)
            )
    return graph.call(head, hidden, outputs=1)


def compose_image_condition_prefill(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: SenseNovaModelConfig,
    *,
    inputs_embeds: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    past_seq_length: tir.TensorHandle,
    current_input_length: tir.TensorHandle,
    sequence_length: int,
    cache_capacity: int,
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Register stages and wire the reference-image condition prefill loop."""
    ports = cache_ports(config, cache_capacity)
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
        layer_ports=ports,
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
        layer_ports=ports,
    )
    head = builder.stage(SenseNovaTextHead(config, bits=bits))

    hidden = inputs_embeds
    with graph.loop(config.num_hidden_layers - 1):
        hidden = graph.call(
            prefix_layers,
            hidden,
            rope_cos,
            rope_sin,
            attention_mask,
            past_seq_length,
            current_input_length,
            outputs=(hidden,),
        )
    hidden = graph.call(
        last_layer,
        hidden,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        outputs=1,
    )
    return graph.call(head, hidden, outputs=1)
