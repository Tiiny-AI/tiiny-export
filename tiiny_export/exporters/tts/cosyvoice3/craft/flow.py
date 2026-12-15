"""Native Craft graph builder for CosyVoice3 10-step CFG/Euler cached chunk-causal Flow DiT."""

from __future__ import annotations

import functools
import inspect
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    define,
    gelu,
    masked_add,
    matmul,
    mish,
    mul,
    nn,
    program,
    reshape,
    softmax,
    sub,
    transpose,
)
from tiiny_craft.weights.policy import QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft import (
    CachePorts,
    CraftGraphSpec,
    SharedPorts,
    default_llm_build_options,
    kv_cache_ports,
    shared_length_ports,
)

from .config import CosyVoice3FlowCraftConfig, euler_schedule


# These blocks have large, time-independent offsets in K on the 2512 checkpoint.
# Removing the offsets before A8 cache quantization preserves the small frame-to-frame differences.
_CENTERED_LAYERS = (2, 3, 4, 5, 7, 17, 18, 19, 20)


@dataclass(frozen=True)
class FlowRotaryTable:
    """COS/SIN table where head 0 uses interleaved-mapped RoPE and heads 1..H-1 are identity."""

    heads: int
    length: int
    dim_head: int
    is_sin: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, self.dim_head, 2, dtype=np.float32) / self.dim_head))
        positions = np.arange(self.length, dtype=np.float32)
        phase = np.outer(positions, inv_freq)
        angles = np.concatenate((phase, phase), axis=-1)
        table = (
            np.zeros((1, self.heads, self.length, self.dim_head), dtype=np.float32)
            if self.is_sin
            else np.ones((1, self.heads, self.length, self.dim_head), dtype=np.float32)
        )
        table[:, 0] = np.sin(angles) if self.is_sin else np.cos(angles)
        return np.ascontiguousarray(table.astype(np.float32))


@dataclass(frozen=True)
class ZerosTable:
    """Zero constant tensor builder."""

    shape: tuple[int, ...]

    def build(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float32)


class FlowEntry(nn.Model):
    """Build CFG batch-2 conditioning tensors and slice cached Flow RoPE tables."""

    def __init__(self, cfg: CosyVoice3FlowCraftConfig, *, frames: int, capacity: int, first_head_only: bool) -> None:
        self.frames = int(frames)
        rope_len = int(capacity) + max(int(capacity), self.frames)
        heads = 1 if first_head_only else cfg.heads
        self.cos_table = DerivedConstant(
            f"cosyvoice3.flow.cos.h{heads}.l{rope_len}.d{cfg.dim_head}",
            (1, heads, rope_len, cfg.dim_head),
            "float16",
            FlowRotaryTable(heads, rope_len, cfg.dim_head, False),
        )
        self.sin_table = DerivedConstant(
            f"cosyvoice3.flow.sin.h{heads}.l{rope_len}.d{cfg.dim_head}",
            (1, heads, rope_len, cfg.dim_head),
            "float16",
            FlowRotaryTable(heads, rope_len, cfg.dim_head, True),
        )
        self.zero_mel = DerivedConstant(
            f"cosyvoice3.flow.zmel.c{cfg.mel_dim}.f{self.frames}",
            (1, cfg.mel_dim, self.frames),
            "float16",
            ZerosTable((1, cfg.mel_dim, self.frames)),
        )
        self.zero_mu = DerivedConstant(
            f"cosyvoice3.flow.zmu.c{cfg.mu_dim}.f{self.frames}",
            (1, cfg.mu_dim, self.frames),
            "float16",
            ZerosTable((1, cfg.mu_dim, self.frames)),
        )
        self.zero_spk = DerivedConstant(
            f"cosyvoice3.flow.zspk.c{cfg.spk_dim}",
            (1, cfg.spk_dim),
            "float16",
            ZerosTable((1, cfg.spk_dim)),
        )

    @component(checkpoint="")
    def forward(
        self,
        mu: Tensor,
        cond: Tensor,
        speaker: Tensor,
        mask: Tensor,
        shared: SharedPorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mu_2 = concat((mu, self.zero_mu.value()), dim=0)
        cond_2 = concat((cond, self.zero_mel.value()), dim=0)
        spk_2 = concat((speaker, self.zero_spk.value()), dim=0)
        mask_2 = concat((mask, mask), dim=0)
        cos = DynamicSlice(self.frames, 2)(self.cos_table.value(), shared.valid)
        sin = DynamicSlice(self.frames, 2)(self.sin_table.value(), shared.valid)
        return mu_2, cond_2, spk_2, mask_2, cos, sin


class FlowStepInput(nn.Model):
    """Project the CFG inputs and apply two causal grouped convolutions."""

    def __init__(self, cfg: CosyVoice3FlowCraftConfig, *, frames: int, head_bits: int) -> None:
        self.frames = int(frames)
        self.dim = cfg.dim
        self.spk_dim = cfg.spk_dim
        self.history = cfg.conv_history
        self.proj = nn.Linear(cfg.proj_in_dim, cfg.dim, bias=True, bits=head_bits)
        # The checkpoint has 64 channels per group. Keep the projection and both histories in frame order.
        precision = QuantizationPolicy(weights=WeightQuantization(bits=head_bits))
        self.conv1 = nn.Conv2d(
            cfg.dim, cfg.dim, (1, cfg.conv_kernel_size), groups=cfg.conv_groups, layout="NHWC", precision=precision
        )
        self.conv2 = nn.Conv2d(
            cfg.dim, cfg.dim, (1, cfg.conv_kernel_size), groups=cfg.conv_groups, layout="NHWC", precision=precision
        )
        self.zero_spk_frame = DerivedConstant(
            f"cosyvoice3.flow.spk_frame.f{self.frames}.d{cfg.spk_dim}",
            (2, self.frames, cfg.spk_dim),
            "float16",
            ZerosTable((2, self.frames, cfg.spk_dim)),
        )
        w_per_group = cfg.dim // cfg.conv_groups
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding("input_embed.proj.weight", absolute=True),
                "proj.bias": CheckpointBinding("input_embed.proj.bias", absolute=True),
                "conv1.weight": CheckpointBinding(
                    "input_embed.conv_pos_embed.conv1.0.weight",
                    (TensorTransform("reshape", (cfg.dim, w_per_group, 1, cfg.conv_kernel_size)),),
                    absolute=True,
                ),
                "conv1.bias": CheckpointBinding("input_embed.conv_pos_embed.conv1.0.bias", absolute=True),
                "conv2.weight": CheckpointBinding(
                    "input_embed.conv_pos_embed.conv2.0.weight",
                    (TensorTransform("reshape", (cfg.dim, w_per_group, 1, cfg.conv_kernel_size)),),
                    absolute=True,
                ),
                "conv2.bias": CheckpointBinding("input_embed.conv_pos_embed.conv2.0.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(
        self,
        sample: Tensor,
        mu_2: Tensor,
        cond_2: Tensor,
        spk_2: Tensor,
        past_conv_0: Tensor,
        past_conv_1: Tensor,
        shared: SharedPorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_x = concat((sample, sample), dim=0)
        spk_exp = add(self.zero_spk_frame.value(), reshape(spk_2, (2, 1, self.spk_dim)))
        cat = concat(
            (
                transpose(batch_x, (0, 2, 1)),
                transpose(cond_2, (0, 2, 1)),
                transpose(mu_2, (0, 2, 1)),
                spk_exp,
            ),
            dim=-1,
        )
        projected = self.proj(cat)
        context_shape = (2, 1, self.frames + self.history, self.dim)
        output_shape = (2, self.frames, self.dim)
        first_context = concat((reshape(past_conv_0, (2, self.history, self.dim)), projected), dim=1)
        first = mish(reshape(self.conv1(reshape(first_context, context_shape)), output_shape))
        second_context = concat((reshape(past_conv_1, (2, self.history, self.dim)), first), dim=1)
        second = mish(reshape(self.conv2(reshape(second_context, context_shape)), output_shape))
        next_0 = reshape(DynamicSlice(self.history, 1)(first_context, shared.current), (2, 1, self.history, self.dim))
        next_1 = reshape(DynamicSlice(self.history, 1)(second_context, shared.current), (2, 1, self.history, self.dim))
        return add(projected, second), next_0, next_1


class FlowDiTBlock(nn.Model):
    """Cached Flow DiT block with pre-folded Euler-step AdaLN modulation."""

    def __init__(
        self,
        cfg: CosyVoice3FlowCraftConfig,
        *,
        step_idx: int,
        layer_idx: int,
        frames: int,
        attention_bits: int,
        ffn_bits: int,
        use_flash_attention: bool = False,
    ) -> None:
        self.frames = int(frames)
        self.heads = cfg.heads
        self.dim_head = cfg.dim_head
        self.inner_dim = cfg.inner_dim
        self.scale = 1.0 / math.sqrt(self.dim_head)
        self.attn_qk_scale = float(cfg.attn_qk_scale)
        self.use_flash_attention = bool(use_flash_attention)
        self.first_head_only = attention_bits == 8 and self.heads > 1
        self.center_keys = self.first_head_only and layer_idx in _CENTERED_LAYERS

        self.attn_norm = nn.LayerNorm(
            cfg.dim, eps=1e-6, elementwise_affine=True, bias=not self.center_keys, force_fp32=True
        )
        self.to_q = nn.Linear(cfg.dim, cfg.inner_dim, bias=True, bits=attention_bits)
        self.to_k = nn.Linear(cfg.dim, cfg.inner_dim, bias=True, bits=attention_bits)
        self.to_v = nn.Linear(cfg.dim, cfg.inner_dim, bias=True, bits=attention_bits)
        self.to_out = nn.Linear(cfg.inner_dim, cfg.dim, bias=True, bits=attention_bits)
        self.rope = RoPE()
        self.k_cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.v_cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        if self.use_flash_attention:
            self.attention = FlashAttention(
                num_heads=self.heads,
                num_kv_heads=self.heads,
                is_causal=False,
                softmax_exp_scale=self.attn_qk_scale,
            )

        self.ff_norm = nn.LayerNorm(cfg.dim, eps=1e-6, elementwise_affine=True, bias=True, force_fp32=True)
        self.ff_in = nn.Linear(cfg.dim, cfg.ff_inner_dim, bias=True, bits=ffn_bits)
        self.ff_out = nn.Linear(cfg.ff_inner_dim, cfg.dim, bias=True, bits=ffn_bits)
        self.gate_msa = nn.Parameter((1, 1, cfg.dim))
        self.gate_mlp = nn.Parameter((1, 1, cfg.dim))

        blk = f"transformer_blocks.{layer_idx}"
        adaln = f"craft.cosyvoice3.flow_adaln.{step_idx}.{layer_idx}"
        bindings = {
            "attn_norm.weight": CheckpointBinding(f"{adaln}|msa_w", absolute=True),
            "gate_msa": CheckpointBinding(f"{adaln}|gate_msa", absolute=True),
            "ff_norm.weight": CheckpointBinding(f"{adaln}|mlp_w", absolute=True),
            "ff_norm.bias": CheckpointBinding(f"{adaln}|mlp_b", absolute=True),
            "gate_mlp": CheckpointBinding(f"{adaln}|gate_mlp", absolute=True),
            "to_q.weight": CheckpointBinding(f"craft.cosyvoice3.flow_qk.{layer_idx}|to_q|weight", absolute=True),
            "to_k.weight": CheckpointBinding(f"craft.cosyvoice3.flow_qk.{layer_idx}|to_k|weight", absolute=True),
            "to_v.weight": CheckpointBinding(f"{blk}.attn.to_v.weight", absolute=True),
            "to_out.weight": CheckpointBinding(f"{blk}.attn.to_out.0.weight", absolute=True),
            "to_out.bias": CheckpointBinding(f"{blk}.attn.to_out.0.bias", absolute=True),
            "ff_in.weight": CheckpointBinding(f"{blk}.ff.ff.0.0.weight", absolute=True),
            "ff_in.bias": CheckpointBinding(f"{blk}.ff.ff.0.0.bias", absolute=True),
            "ff_out.weight": CheckpointBinding(f"{blk}.ff.ff.2.weight", absolute=True),
            "ff_out.bias": CheckpointBinding(f"{blk}.ff.ff.2.bias", absolute=True),
        }
        if self.center_keys:
            for role in ("to_q", "to_k", "to_v"):
                bindings[f"{role}.bias"] = CheckpointBinding(f"{adaln}|{role}_bias", absolute=True)
        else:
            bindings["attn_norm.bias"] = CheckpointBinding(f"{adaln}|msa_b", absolute=True)
            for role in ("to_q", "to_k"):
                bindings[f"{role}.bias"] = CheckpointBinding(
                    f"craft.cosyvoice3.flow_qk.{layer_idx}|{role}|bias", absolute=True
                )
            bindings["to_v.bias"] = CheckpointBinding(f"{blk}.attn.to_v.bias", absolute=True)
        self.set_checkpoint_bindings(bindings)

    @component(checkpoint="")
    def forward(
        self,
        hidden: Tensor,
        mask_2: Tensor,
        attention_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        normed = self.attn_norm(hidden)
        q = transpose(reshape(self.to_q(normed), (2, self.frames, self.heads, self.dim_head)), (0, 2, 1, 3))
        k = transpose(reshape(self.to_k(normed), (2, self.frames, self.heads, self.dim_head)), (0, 2, 1, 3))
        v = transpose(reshape(self.to_v(normed), (2, self.frames, self.heads, self.dim_head)), (0, 2, 1, 3))

        if self.first_head_only:
            rq = self.rope(Slice(1, 0, 1)(q), rope_cos, rope_sin)
            q = concat((rq, Slice(1, 1, self.heads)(q)), dim=1)
            rk = self.rope(Slice(1, 0, 1)(k), rope_cos, rope_sin)
            if self.center_keys:
                # Only head 0 rotates. Subtract the same vector at every position *after* rotation.
                offset = Slice(0, 0, self.dim_head)(self.to_k.bias.value())
                rk = sub(rk, reshape(offset, (1, 1, 1, self.dim_head)))
            k = concat((rk, Slice(1, 1, self.heads)(k)), dim=1)
        else:
            q = self.rope(q, rope_cos, rope_sin)
            k = self.rope(k, rope_cos, rope_sin)
        k = self.k_cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.v_cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)

        if self.use_flash_attention:
            # Masked prefix attention takes one sequence per call. Keep each CFG mask and
            # read only the populated KV prefix, including the current partial chunk.
            branches = []
            for i in range(2):
                take = Slice(0, i, i + 1)
                branches.append(
                    self.attention(
                        take(q),
                        take(k),
                        take(v),
                        mask=take(attention_mask),
                        past_seq_length=shared.valid,
                        current_input_length=shared.current,
                    )
                )
            attn = transpose(concat(branches, dim=0), (0, 2, 1, 3))
        else:
            scores = masked_add(matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2))), attention_mask)
            probs = softmax(scores, dim=-1, exp_scale=self.attn_qk_scale)
            attn = transpose(matmul(probs, v), (0, 2, 1, 3))
        attn_out = mul(
            self.to_out(reshape(attn, (2, self.frames, self.inner_dim))),
            transpose(mask_2, (0, 2, 1)),
        )
        hidden = add(hidden, mul(attn_out, self.gate_msa.value()))
        ff_in = self.ff_norm(hidden)
        ff_out = self.ff_out(gelu(self.ff_in(ff_in), approximate=True))
        return add(hidden, mul(ff_out, self.gate_mlp.value()))


class FlowStepExit(nn.Model):
    """Per-step folded final AdaLN, velocity projection, CFG blending, and Euler update."""

    def __init__(self, cfg: CosyVoice3FlowCraftConfig, *, step_idx: int, dt: float, head_bits: int) -> None:
        self.dt = float(dt)
        self.cfg_rate = float(cfg.cfg_rate)
        self.norm_out = nn.LayerNorm(cfg.dim, eps=1e-6, elementwise_affine=True, bias=True, force_fp32=True)
        self.proj_out = nn.Linear(cfg.dim, cfg.mel_dim, bias=True, bits=head_bits)
        final_key = f"craft.cosyvoice3.flow_final_adaln.{step_idx}"
        self.set_checkpoint_bindings(
            {
                "norm_out.weight": CheckpointBinding(f"{final_key}|w", absolute=True),
                "norm_out.bias": CheckpointBinding(f"{final_key}|b", absolute=True),
                "proj_out.weight": CheckpointBinding("proj_out.weight", absolute=True),
                "proj_out.bias": CheckpointBinding("proj_out.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, sample: Tensor, hidden: Tensor) -> Tensor:
        pred = transpose(self.proj_out(self.norm_out(hidden)), (0, 2, 1))
        pos = Slice(0, 0, 1)(pred)
        neg = Slice(0, 1, 2)(pred)
        guided = sub(mul(pos, 1.0 + self.cfg_rate), mul(neg, self.cfg_rate))
        return add(sample, mul(guided, self.dt))


class CosyVoice3FlowModel(nn.Module):
    """Multi-step CFG/Euler cached chunk-causal Flow DiT ``@program``."""

    def __init__(
        self,
        cfg: CosyVoice3FlowCraftConfig,
        *,
        frames: int,
        capacity: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        use_flash_attention: bool = False,
    ) -> None:
        self.num_steps = cfg.num_steps
        self.depth = cfg.depth
        schedule = euler_schedule(cfg.num_steps)
        self.entry = FlowEntry(cfg, frames=frames, capacity=capacity, first_head_only=attention_bits == 8)
        self.step_inputs = nn.ModuleList(
            [FlowStepInput(cfg, frames=frames, head_bits=head_bits) for _ in range(cfg.num_steps)]
        )
        self.blocks = nn.ModuleList(
            [
                FlowDiTBlock(
                    cfg,
                    step_idx=s,
                    layer_idx=layer_idx,
                    frames=frames,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    use_flash_attention=use_flash_attention,
                )
                for s in range(cfg.num_steps)
                for layer_idx in range(cfg.depth)
            ]
        )
        self.step_exits = nn.ModuleList(
            [FlowStepExit(cfg, step_idx=s, dt=schedule[s][1], head_bits=head_bits) for s in range(cfg.num_steps)]
        )

    def _run_flow(
        self,
        noise: Tensor,
        mu: Tensor,
        cond: Tensor,
        speaker: Tensor,
        mask: Tensor,
        attention_mask: Tensor,
        past_convs: tuple[Tensor, ...],
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        mu_2, cond_2, spk_2, mask_2, rope_cos, rope_sin = self.entry(mu, cond, speaker, mask, shared)
        sample = noise
        present_convs: list[Tensor] = []
        for s in range(self.num_steps):
            hidden, next_c0, next_c1 = self.step_inputs[s](
                sample,
                mu_2,
                cond_2,
                spk_2,
                past_convs[2 * s],
                past_convs[2 * s + 1],
                shared,
            )
            present_convs.extend((next_c0, next_c1))
            base = s * self.depth
            for layer_idx in range(self.depth):
                hidden = self.blocks[base + layer_idx](
                    hidden,
                    mask_2,
                    attention_mask,
                    rope_cos,
                    rope_sin,
                    caches[base + layer_idx],
                    shared,
                )
            sample = self.step_exits[s](sample, hidden)
        out: dict[str, Tensor] = {"mel": sample}
        for idx, c in enumerate(present_convs):
            out[f"present_conv_{idx}"] = c
        return out


def _make_flow_forward(num_steps: int):
    conv_count = 2 * num_steps
    params = [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("noise", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("mu", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("cond", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("speaker", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("mask", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("attention_mask", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        *(inspect.Parameter(f"past_conv_{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD) for i in range(conv_count)),
        inspect.Parameter("caches", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("shared", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
    sig = inspect.Signature(params)

    def _forward(self: CosyVoice3FlowModel, *args: Any, **kwargs: Any) -> dict[str, Tensor]:
        bound = sig.bind(self, *args, **kwargs).arguments
        return self._run_flow(
            bound["noise"],
            bound["mu"],
            bound["cond"],
            bound["speaker"],
            bound["mask"],
            bound["attention_mask"],
            tuple(bound[f"past_conv_{i}"] for i in range(conv_count)),
            bound["caches"],
            bound["shared"],
        )

    _forward.__signature__ = sig  # type: ignore[attr-defined]
    return program(_forward)


@functools.lru_cache(maxsize=None)
def _flow_model_class(num_steps: int) -> type[CosyVoice3FlowModel]:
    return type(
        f"CosyVoice3Flow{num_steps}StepModel",
        (CosyVoice3FlowModel,),
        {"forward": _make_flow_forward(num_steps)},
    )


def define_cosyvoice3_flow(
    cfg: CosyVoice3FlowCraftConfig,
    *,
    frames: int,
    capacity: int | None = None,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    use_flash_attention: bool = False,
) -> ProgramDefinition:
    cap = cfg.cache_length if capacity is None else int(capacity)
    model = _flow_model_class(cfg.num_steps)(
        cfg,
        frames=frames,
        capacity=cap,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        use_flash_attention=use_flash_attention,
    )
    conv_spec = tir.TensorSpec((2, 1, cfg.conv_history, cfg.dim))
    kv_spec = (2, cfg.heads, cap, cfg.dim_head)
    caches = tuple(kv_cache_ports(kv_spec, cache_hmfp=False) for _ in range(cfg.num_steps * cfg.depth))
    return define(
        model,
        tir.TensorSpec((1, cfg.mel_dim, frames)),
        tir.TensorSpec((1, cfg.mu_dim, frames)),
        tir.TensorSpec((1, cfg.mel_dim, frames)),
        tir.TensorSpec((1, cfg.spk_dim)),
        tir.TensorSpec((1, 1, frames)),
        tir.TensorSpec((2, 1, frames, cap)),
        *(conv_spec for _ in range(2 * cfg.num_steps)),
        caches,
        shared_length_ports(),
    )


def build_cosyvoice3_flow_spec(
    cfg: CosyVoice3FlowCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    frames: int,
    capacity: int | None = None,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    use_flash_attention: bool = False,
) -> CraftGraphSpec:
    cap = cfg.cache_length if capacity is None else int(capacity)
    defn = define_cosyvoice3_flow(
        cfg,
        frames=frames,
        capacity=cap,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        use_flash_attention=use_flash_attention,
    )
    inputs: dict[str, tir.TensorSpec] = {
        "noise": tir.TensorSpec((1, cfg.mel_dim, frames)),
        "mu": tir.TensorSpec((1, cfg.mu_dim, frames)),
        "cond": tir.TensorSpec((1, cfg.mel_dim, frames)),
        "speaker": tir.TensorSpec((1, cfg.spk_dim)),
        "mask": tir.TensorSpec((1, 1, frames)),
        "attention_mask": tir.TensorSpec((2, 1, frames, cap)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    conv_spec = tir.TensorSpec((2, 1, cfg.conv_history, cfg.dim))
    outputs: dict[str, tir.TensorSpec] = {"mel": tir.TensorSpec((1, cfg.mel_dim, frames))}
    for idx in range(2 * cfg.num_steps):
        inputs[f"past_conv_{idx}"] = conv_spec
        outputs[f"present_conv_{idx}"] = conv_spec
    return CraftGraphSpec(
        component="flow",
        bucket=bucket,
        name=graph_name,
        weight_group="flow",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_steps * cfg.depth,
            cache_hmfp=False,
            flash_attention=2 if use_flash_attention else 0,
        ),
        inputs=inputs,
        outputs=outputs,
    )


__all__ = [
    "CosyVoice3FlowModel",
    "FlowRotaryTable",
    "ZerosTable",
    "build_cosyvoice3_flow_spec",
    "define_cosyvoice3_flow",
]
