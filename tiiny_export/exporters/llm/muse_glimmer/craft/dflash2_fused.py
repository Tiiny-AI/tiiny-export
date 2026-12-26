"""DFlash-2 5-layer block-diffusion draft model declarations for tiiny_craft."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

import numpy as np
import torch
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    GroupMatMul,
    MaskedAdd,
    Slice,
    Softmax,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    constant,
    define,
    mul,
    nn,
    program,
    reshape,
    silu,
    transpose,
)


@dataclass(frozen=True)
class DFlash2Config:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    conv_kernel_size: int
    conv_group_size: int
    sliding_window: int

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> DFlash2Config:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        df = raw["dflash_config"]
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            vocab_size=int(raw["vocab_size"]),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float((raw.get("rope_parameters") or {}).get("rope_theta", 500000.0)),
            block_size=int(df.get("block_size", 16)),
            mask_token_id=int(df["mask_token_id"]),
            target_layer_ids=tuple(int(x) for x in df["target_layer_ids"]),
            conv_kernel_size=int(df.get("conv_kernel_size", 2)),
            conv_group_size=int(df.get("conv_group_size", 16)),
            sliding_window=int(raw.get("sliding_window", 2048)),
        )


@dataclass(frozen=True)
class ZerosBlock:
    shape: tuple[int, ...]

    def build(self):
        return np.zeros(self.shape, dtype=np.float16)


@dataclass(frozen=True)
class DraftRopeTable:
    head_dim: int
    rope_theta: float
    length: int
    part: Literal["cos", "sin"]

    def build(self):
        inv = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(torch.arange(self.length, dtype=torch.float32), inv)
        angles = torch.cat((freqs, freqs), dim=-1)
        vals = angles.cos() if self.part == "cos" else angles.sin()
        return np.ascontiguousarray(vals.numpy())


class GroupedDynamicConv2Tap(nn.Module):
    """DFlash-2 grouped dynamic causal 2-tap depthwise conv (matches sglang _grouped_conv)."""

    def __init__(self, hidden_size: int, block_size: int, group_size: int, bits: int = 8):
        if hidden_size % group_size:
            raise ValueError(f"group_size={group_size} must divide hidden_size={hidden_size}")
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.taps = 2
        # Checkpoint base_kernel has shape [2, 2, hidden_size] -> [side, tap, channel]
        self.base_kernel = nn.Parameter((2, 2, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * self.taps * self.num_groups, bias=False, bits=bits
        )
        self.zeros_pad = DerivedConstant(
            f"dflash2.conv_zero.{self.num_groups}.{group_size}",
            (1, 1, self.num_groups, group_size),
            "float16",
            ZerosBlock((1, 1, self.num_groups, group_size)),
        )

    def _apply(self, x: Tensor, delta_side: Tensor, side_idx: int) -> Tensor:
        bs, g, gs = self.block_size, self.num_groups, self.group_size
        blocks = reshape(x, (1, bs, g, gs))
        base_s = Slice(0, side_idx, side_idx + 1)(constant(self.base_kernel.value()))
        b0 = reshape(Slice(1, 0, 1)(base_s), (1, 1, g, gs))
        b1 = reshape(Slice(1, 1, 2)(base_s), (1, 1, g, gs))
        d0 = reshape(Slice(2, 0, 1)(delta_side), (1, bs, g, 1))
        d1 = reshape(Slice(2, 1, 2)(delta_side), (1, bs, g, 1))
        c0 = add(b0, d0)
        c1 = add(b1, d1)
        shifted = concat([self.zeros_pad.value(), Slice(1, 0, bs - 1)(blocks)], dim=1)
        return reshape(add(mul(c0, blocks), mul(c1, shifted)), (1, bs, self.hidden_size))

    def prepare(self, x: Tensor) -> tuple[Tensor, Tensor]:
        proj = reshape(self.kernel_projection(x), (1, self.block_size, 2, self.taps, self.num_groups))
        d_in = reshape(Slice(2, 0, 1)(proj), (1, self.block_size, self.taps, self.num_groups))
        d_out = reshape(Slice(2, 1, 2)(proj), (1, self.block_size, self.taps, self.num_groups))
        return self._apply(x, d_in, 0), d_out

    def finish(self, x: Tensor, d_out: Tensor) -> Tensor:
        return self._apply(x, d_out, 1)


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: DFlash2Config, *, bits: int = 4):
        self.cfg = cfg
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=False, bits=bits)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, bits=bits)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, bits=bits)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=False, bits=bits)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.scale = cfg.head_dim**-0.5

    def forward(self, hidden: Tensor, ctx_k: Tensor, ctx_v: Tensor, cos_q: Tensor, sin_q: Tensor, rope) -> Tensor:
        cfg = self.cfg
        bs = cfg.block_size
        q = self.q_norm(reshape(self.q_proj(hidden), (1, bs, cfg.num_attention_heads, cfg.head_dim)))
        k = self.k_norm(reshape(self.k_proj(hidden), (1, bs, cfg.num_key_value_heads, cfg.head_dim)))
        v = reshape(self.v_proj(hidden), (1, bs, cfg.num_key_value_heads, cfg.head_dim))
        q = transpose(q, (0, 2, 1, 3))
        k = transpose(k, (0, 2, 1, 3))
        v = transpose(v, (0, 2, 1, 3))
        q = mul(rope(q, cos_q, sin_q), self.scale)
        k = rope(k, cos_q, sin_q)
        # Concatenate target context KV (already RoPE'd) with draft block KV (non-causal within block)
        k_all = concat([ctx_k, k], dim=2)
        v_all = concat([ctx_v, v], dim=2)
        rep = cfg.num_attention_heads // cfg.num_key_value_heads
        scores = GroupMatMul(rep)(q, transpose(k_all, (0, 1, 3, 2)))
        probs = Softmax(dim=-1)(scores)
        out = GroupMatMul(rep)(probs, v_all)
        return self.o_proj(reshape(transpose(out, (0, 2, 1, 3)), (1, bs, cfg.num_attention_heads * cfg.head_dim)))


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: DFlash2Config, *, bits: int = 4):
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=bits)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=bits)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class DFlash2Layer(nn.Model):
    def __init__(self, cfg: DFlash2Config, *, bits: int = 4):
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention_conv = GroupedDynamicConv2Tap(cfg.hidden_size, cfg.block_size, cfg.conv_group_size)
        self.self_attn = DFlash2Attention(cfg, bits=bits)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp_conv = GroupedDynamicConv2Tap(cfg.hidden_size, cfg.block_size, cfg.conv_group_size)
        self.mlp = DFlash2MLP(cfg, bits=bits)
        self.rope = nn.RoPE()

    @component
    def forward(self, hidden: Tensor, cache: DraftCachePorts[Tensor], shared: DraftSharedPorts[Tensor]) -> Tensor:
        res = hidden
        x = self.input_layernorm(hidden)
        x, attn_k = self.attention_conv.prepare(x)
        x = self.self_attn(x, cache.key, cache.value, shared.cos_q, shared.sin_q, self.rope)
        x = self.attention_conv.finish(x, attn_k)
        h = add(res, x)
        res = h
        y = self.post_attention_layernorm(h)
        y, mlp_k = self.mlp_conv.prepare(y)
        y = self.mlp(y)
        y = self.mlp_conv.finish(y, mlp_k)
        return add(res, y)


class DFlash2DraftNorm(nn.Model):
    def __init__(self, cfg: DFlash2Config):
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("norm.weight", absolute=True)})

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


T = TypeVar("T")


@dataclass(frozen=True)
class DraftCachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class DraftSharedPorts(Generic[T]):
    cos_q: T
    sin_q: T


class DFlash2DraftModel(nn.Module):
    """Non-causal 5-layer DFlash-2 block drafter taking pre-projected target context KV."""

    def __init__(self, cfg: DFlash2Config, *, bits: int = 4):
        self.cfg = cfg
        self.layers = nn.ModuleList(
            (DFlash2Layer(cfg, bits=bits) for _ in range(cfg.num_hidden_layers)),
            checkpoint="layers",
        )
        self.norm = DFlash2DraftNorm(cfg)

    @program
    def forward(
        self,
        noise_embeds: Tensor,
        caches: tuple[DraftCachePorts[Tensor], ...],
        shared: DraftSharedPorts[Tensor],
    ) -> Tensor:
        h = noise_embeds
        for layer, cache in zip(self.layers, caches, strict=True):
            h = layer(h, cache, shared)
        return self.norm(h)


class LayerKVProj(nn.Model):
    def __init__(self, cfg: DFlash2Config, layer_idx: int, seq_len: int, *, bits: int = 4):
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, bits=bits)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False, bits=bits)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.rope = nn.RoPE()
        self.cfg = cfg
        self.seq_len = seq_len
        self.set_checkpoint_bindings(
            {
                "k_proj.weight": CheckpointBinding(f"layers.{layer_idx}.self_attn.k_proj.weight", absolute=True),
                "v_proj.weight": CheckpointBinding(f"layers.{layer_idx}.self_attn.v_proj.weight", absolute=True),
                "k_norm.weight": CheckpointBinding(f"layers.{layer_idx}.self_attn.k_norm.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, shared: DraftSharedPorts[Tensor]) -> tuple[Tensor, Tensor]:
        bs = self.seq_len
        k = self.k_norm(reshape(self.k_proj(hidden), (1, bs, self.cfg.num_key_value_heads, self.cfg.head_dim)))
        v = reshape(self.v_proj(hidden), (1, bs, self.cfg.num_key_value_heads, self.cfg.head_dim))
        k = transpose(k, (0, 2, 1, 3))
        v = transpose(v, (0, 2, 1, 3))
        return self.rope(k, shared.cos_q, shared.sin_q), v


class DraftContextEncoder(nn.Model):
    def __init__(self, cfg: DFlash2Config, *, bits: int = 4):
        in_dim = cfg.hidden_size * len(cfg.target_layer_ids)
        self.fc = nn.Linear(in_dim, cfg.hidden_size, bias=False, bits=bits)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.set_checkpoint_bindings(
            {
                "fc.weight": CheckpointBinding("fc.weight", absolute=True),
                "hidden_norm.weight": CheckpointBinding("hidden_norm.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, tapped: Tensor) -> Tensor:
        return self.hidden_norm(self.fc(tapped))


class DraftContextModel(nn.Module):
    def __init__(self, cfg: DFlash2Config, seq_len: int, *, bits: int = 4):
        self.enc = DraftContextEncoder(cfg, bits=bits)
        self.layers = nn.ModuleList(
            (LayerKVProj(cfg, i, seq_len, bits=bits) for i in range(cfg.num_hidden_layers)),
            checkpoint="layers",
        )

    @program
    def forward(self, tapped: Tensor, shared: DraftSharedPorts[Tensor]):
        h = self.enc(tapped)
        outs = []
        for layer in self.layers:
            k, v = layer(h, shared)
            outs.append(k)
            outs.append(v)
        return tuple(outs)


class DFlash2CraftPipeline:
    """Lazy wrapper exposing DFlash2 graphs through CraftExportPipeline."""

    @staticmethod
    def build_pipeline(assistant_dir: str, model_name: str, *, ctx_window: int = 256, bits: int = 4):
        from tiiny_export.exporters.common.craft import (
            CraftExportPipeline,
            CraftGraphSpec,
            default_llm_build_options,
        )

        class _Pipeline(CraftExportPipeline):
            def __init__(self):
                super().__init__(model_dir=assistant_dir, model_name=model_name)
                self.cfg = DFlash2Config.from_model_dir(assistant_dir)
                self.ctx_window = ctx_window
                self.bits = bits

            def worker_kwargs(self) -> dict:
                return {"ctx_window": self.ctx_window, "bits": self.bits}

            def build_graphs(self) -> list[CraftGraphSpec]:
                cfg = self.cfg
                opts = default_llm_build_options(
                    num_layers=cfg.num_hidden_layers,
                    cache_hmfp=False,
                    opt_level=2,
                    subgraph_level=0,
                    loop_layout=None,
                )
                dm = DFlash2DraftModel(cfg, bits=self.bits)
                kv_spec = tir.TensorSpec((1, cfg.num_key_value_heads, self.ctx_window, cfg.head_dim))
                rope_spec = tir.TensorSpec((1, 1, cfg.block_size, cfg.head_dim))
                draft_def = define(
                    dm,
                    tir.TensorSpec((1, cfg.block_size, cfg.hidden_size)),
                    tuple(DraftCachePorts(kv_spec, kv_spec) for _ in range(cfg.num_hidden_layers)),
                    DraftSharedPorts(rope_spec, rope_spec),
                )
                cm = DraftContextModel(cfg, cfg.block_size, bits=self.bits)
                ctx_def = define(
                    cm,
                    tir.TensorSpec((1, cfg.block_size, cfg.hidden_size * len(cfg.target_layer_ids))),
                    DraftSharedPorts(rope_spec, rope_spec),
                )
                return [
                    CraftGraphSpec(
                        component="dflash2",
                        bucket=f"block_s{cfg.block_size}_c{self.ctx_window}",
                        name=f"{self.model_name}_dflash2_block_s{cfg.block_size}_c{self.ctx_window}",
                        weight_group="dflash2",
                        program=draft_def.program,
                        registry=draft_def.weight_registry,
                        compile_options=opts,
                    ),
                    CraftGraphSpec(
                        component="dflash2",
                        bucket=f"ctx_s{cfg.block_size}",
                        name=f"{self.model_name}_dflash2_ctx_s{cfg.block_size}",
                        weight_group="dflash2",
                        program=ctx_def.program,
                        registry=ctx_def.weight_registry,
                        compile_options=opts,
                    ),
                ]

        return _Pipeline()


def export_dflash2_bundle(
    *,
    assistant_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    ctx_window: int = 256,
    bits: int = 4,
):
    """Compile and materialize DFlash-2 draft_block + draft_ctx into a Craft bundle."""
    pipeline = DFlash2CraftPipeline.build_pipeline(
        assistant_dir, model_name, ctx_window=ctx_window, bits=bits
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir)
