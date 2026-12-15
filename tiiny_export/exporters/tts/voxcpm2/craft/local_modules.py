"""Craft feat_encoder and fused 9-step CFG APG DiT graphs for VoxCPM2."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    Slice,
    Tensor,
    add,
    concat,
    constant,
    div,
    expand,
    mul,
    nn,
    reduce_sum,
    reshape,
    silu,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .config import VoxCPM2CraftConfig
from .minicpm import VoxCPM2StaticLayer, make_linear


class VoxCPM2FeatEncoderEntry(nn.Model):
    """Project audio patches [1, T, P, D] and prepend learnable CLS special_token."""

    def __init__(self, cfg: VoxCPM2CraftConfig, *, patch_count: int, head_bits: int) -> None:
        self.patch_count = patch_count
        self.patch_size = cfg.patch_size
        self.enc_hidden = cfg.feat_encoder.hidden_size
        self.special_token = nn.Parameter((1, 1, 1, self.enc_hidden))
        self.in_proj = make_linear(cfg.feat_dim, self.enc_hidden, bias=True, bits=head_bits)

    def forward(self, audio_feats: Tensor) -> Tensor:
        proj = self.in_proj(audio_feats)
        special = expand(constant(self.special_token.value()), (1, self.patch_count, 1, self.enc_hidden))
        joined = concat((special, proj), dim=2)
        return reshape(joined, (self.patch_count, self.patch_size + 1, self.enc_hidden))


class VoxCPM2FeatEncoderExit(nn.Model):
    """Extract CLS hidden state after encoder RMSNorm and project to LM width."""

    def __init__(self, cfg: VoxCPM2CraftConfig, *, patch_count: int, head_bits: int) -> None:
        self.patch_count = patch_count
        self.enc_hidden = cfg.feat_encoder.hidden_size
        self.norm = nn.RMSNorm(self.enc_hidden, eps=cfg.feat_encoder.rms_norm_eps)
        self.enc_to_lm_proj = make_linear(self.enc_hidden, cfg.base_lm.hidden_size, bias=True, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("feat_encoder.encoder.norm.weight", absolute=True),
                "enc_to_lm_proj.weight": CheckpointBinding("enc_to_lm_proj.weight", absolute=True),
                "enc_to_lm_proj.bias": CheckpointBinding("enc_to_lm_proj.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        normed = self.norm(hidden)
        cls_out = reshape(Slice(1, 0, 1)(normed), (1, self.patch_count, self.enc_hidden))
        return self.enc_to_lm_proj(cls_out)


def build_voxcpm2_feat_encoder(
    cfg: VoxCPM2CraftConfig,
    *,
    patch_count: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    graph_name: str = "feat_encoder",
) -> ComponentGraph:
    """Build native Craft graph for VoxCPM2 feature encoder."""
    if patch_count <= 0:
        raise ValueError("patch_count must be positive")
    inputs = {"audio_feats": tir.TensorSpec((1, patch_count, cfg.patch_size, cfg.feat_dim))}
    outputs = {"feat_embed": tir.TensorSpec((1, patch_count, cfg.base_lm.hidden_size))}

    builder = GraphBuilder(head_bits)
    graph = tir.GraphBuilder(inputs)

    entry = builder.stage(
        VoxCPM2FeatEncoderEntry(cfg, patch_count=patch_count, head_bits=head_bits),
        prefix="feat_encoder",
    )
    layers = builder.stage(
        VoxCPM2StaticLayer(
            cfg.feat_encoder,
            batch_size=patch_count,
            seq_len=cfg.patch_size + 1,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            rope_tag=f"feat_enc.p{cfg.patch_size + 1}",
        ),
        prefix="feat_encoder.encoder.layers",
        indices=range(cfg.feat_encoder.num_hidden_layers),
    )
    exit_stage = builder.stage(
        VoxCPM2FeatEncoderExit(cfg, patch_count=patch_count, head_bits=head_bits),
        prefix="",
    )

    hidden = graph.call(entry, graph.input("audio_feats"))
    with graph.loop(cfg.feat_encoder.num_hidden_layers):
        hidden = graph.call(layers, hidden, outputs=(hidden,))
    feat_embed = graph.call(exit_stage, hidden)
    return builder.finish(graph_name, "feat_encoder", graph.build({"feat_embed": feat_embed}), inputs, outputs)


@dataclass(frozen=True)
class _VoxCPM2DiTScheduleTable:
    """Host-derived Flow Matching sway-sampling sinusoidal embeddings and dt values."""

    n_timesteps: int
    dit_hidden: int
    mean_mode: bool
    kind: str  # "t" | "dt_emb" | "dt_val"

    def build(self) -> np.ndarray:
        t_span = np.linspace(1.0, 0.0, self.n_timesteps + 1, dtype=np.float32)
        t_span = t_span + (np.cos(np.pi / 2.0 * t_span) - 1.0 + t_span)
        active_t = t_span[1 : self.n_timesteps]
        active_dt = t_span[1 : self.n_timesteps] - t_span[2 : self.n_timesteps + 1]
        if self.kind == "dt_val":
            return np.ascontiguousarray(active_dt.astype(np.float16).reshape(self.n_timesteps - 1, 1, 1))
        vec = (
            active_dt
            if (self.kind == "dt_emb" and self.mean_mode)
            else (np.zeros_like(active_dt) if self.kind == "dt_emb" else active_t)
        )
        half_dim = self.dit_hidden // 2
        emb = math.log(10000.0) / (half_dim - 1)
        freq = np.exp(np.arange(half_dim, dtype=np.float32) * -emb)
        phase = 1000.0 * vec[:, None] * freq[None, :]
        out = np.concatenate((np.sin(phase), np.cos(phase)), axis=-1).astype(np.float16)
        return np.ascontiguousarray(out)


@dataclass(frozen=True)
class _VoxCPM2Zeros:
    """Host-derived zero constant tensor."""

    shape: tuple[int, ...]

    def build(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.float16)


class VoxCPM2DiTPrepare(nn.Model):
    """Precompute loop-invariant CFG conditioning, cond tokens, and all 9 time condition vectors."""

    def __init__(self, cfg: VoxCPM2CraftConfig, *, n_timesteps: int, head_bits: int) -> None:
        lm_h = cfg.base_lm.hidden_size
        dit_h = cfg.dit.hidden_size
        steps = n_timesteps - 1
        self.dit_hidden = dit_h
        self.lm_to_dit_proj = make_linear(lm_h, dit_h, bias=True, bits=head_bits)
        self.res_to_dit_proj = make_linear(lm_h, dit_h, bias=True, bits=head_bits)
        self.cond_proj = make_linear(cfg.feat_dim, dit_h, bias=True, bits=head_bits)
        self.time_mlp_1 = make_linear(dit_h, dit_h, bias=True, bits=head_bits)
        self.time_mlp_2 = make_linear(dit_h, dit_h, bias=True, bits=head_bits)
        self.delta_mlp_1 = make_linear(dit_h, dit_h, bias=True, bits=head_bits)
        self.delta_mlp_2 = make_linear(dit_h, dit_h, bias=True, bits=head_bits)

        self.zero_mu = DerivedConstant(
            f"voxcpm2.dit.zero_mu.{dit_h}", (1, 2, dit_h), "float16", _VoxCPM2Zeros((1, 2, dit_h))
        )
        self.t_embs = DerivedConstant(
            f"voxcpm2.dit.t_emb.s{n_timesteps}.d{dit_h}",
            (steps, dit_h),
            "float16",
            _VoxCPM2DiTScheduleTable(n_timesteps, dit_h, cfg.dit_mean_mode, "t"),
        )
        self.dt_embs = DerivedConstant(
            f"voxcpm2.dit.dt_emb.s{n_timesteps}.d{dit_h}.m{int(cfg.dit_mean_mode)}",
            (steps, dit_h),
            "float16",
            _VoxCPM2DiTScheduleTable(n_timesteps, dit_h, cfg.dit_mean_mode, "dt_emb"),
        )
        self.dt_vals = DerivedConstant(
            f"voxcpm2.dit.dt_val.s{n_timesteps}",
            (steps, 1, 1),
            "float16",
            _VoxCPM2DiTScheduleTable(n_timesteps, dit_h, cfg.dit_mean_mode, "dt_val"),
        )
        self.set_checkpoint_bindings(
            {
                "lm_to_dit_proj.weight": CheckpointBinding("lm_to_dit_proj.weight", absolute=True),
                "lm_to_dit_proj.bias": CheckpointBinding("lm_to_dit_proj.bias", absolute=True),
                "res_to_dit_proj.weight": CheckpointBinding("res_to_dit_proj.weight", absolute=True),
                "res_to_dit_proj.bias": CheckpointBinding("res_to_dit_proj.bias", absolute=True),
                "cond_proj.weight": CheckpointBinding("feat_decoder.estimator.cond_proj.weight", absolute=True),
                "cond_proj.bias": CheckpointBinding("feat_decoder.estimator.cond_proj.bias", absolute=True),
                "time_mlp_1.weight": CheckpointBinding(
                    "feat_decoder.estimator.time_mlp.linear_1.weight", absolute=True
                ),
                "time_mlp_1.bias": CheckpointBinding("feat_decoder.estimator.time_mlp.linear_1.bias", absolute=True),
                "time_mlp_2.weight": CheckpointBinding(
                    "feat_decoder.estimator.time_mlp.linear_2.weight", absolute=True
                ),
                "time_mlp_2.bias": CheckpointBinding("feat_decoder.estimator.time_mlp.linear_2.bias", absolute=True),
                "delta_mlp_1.weight": CheckpointBinding(
                    "feat_decoder.estimator.delta_time_mlp.linear_1.weight", absolute=True
                ),
                "delta_mlp_1.bias": CheckpointBinding(
                    "feat_decoder.estimator.delta_time_mlp.linear_1.bias", absolute=True
                ),
                "delta_mlp_2.weight": CheckpointBinding(
                    "feat_decoder.estimator.delta_time_mlp.linear_2.weight", absolute=True
                ),
                "delta_mlp_2.bias": CheckpointBinding(
                    "feat_decoder.estimator.delta_time_mlp.linear_2.bias", absolute=True
                ),
            }
        )

    def forward(
        self,
        lm_hidden: Tensor,
        residual_hidden: Tensor,
        cond: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu_pos = reshape(
            concat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1),
            (1, 2, self.dit_hidden),
        )
        mu_cfg = concat((mu_pos, self.zero_mu.value()), dim=0)
        cond_proj = self.cond_proj(transpose(cond, (0, 2, 1)))
        cond_cfg = concat((cond_proj, cond_proj), dim=0)
        t_cond = self.time_mlp_2(silu(self.time_mlp_1(self.t_embs.value())))
        dt_cond = self.delta_mlp_2(silu(self.delta_mlp_1(self.dt_embs.value())))
        return mu_cfg, cond_cfg, add(t_cond, dt_cond), self.dt_vals.value()


class VoxCPM2DiTStepEntry(nn.Model):
    """Gather the active time and project the latent once for both CFG branches."""

    def __init__(self, cfg: VoxCPM2CraftConfig, *, step: int, head_bits: int) -> None:
        self.step = step
        self.dit_hidden = cfg.dit.hidden_size
        self.in_proj = make_linear(cfg.feat_dim, self.dit_hidden, bias=True, bits=head_bits)

    def forward(
        self, x: Tensor, mu_cfg: Tensor, time_conditions: Tensor, cond_cfg: Tensor, dt_vals: Tensor
    ) -> tuple[Tensor, Tensor]:
        t_row = reshape(Slice(0, self.step, self.step + 1)(time_conditions), (1, 1, self.dit_hidden))
        dt_step = Slice(0, self.step, self.step + 1)(dt_vals)
        projected = self.in_proj(transpose(x, (0, 2, 1)))
        t_step = concat((t_row, t_row), dim=0)
        x_cfg = concat((projected, projected), dim=0)
        return concat((mu_cfg, t_step, cond_cfg, x_cfg), dim=1), dt_step


class VoxCPM2DiTStepExit(nn.Model):
    """Shared DiT output projection, CFG-Zero* rescaling, and Euler step update."""

    def __init__(self, cfg: VoxCPM2CraftConfig, *, head_bits: int) -> None:
        self.feat_dim = cfg.feat_dim
        self.patch_size = cfg.patch_size
        self.start = 3 + cfg.patch_size
        self.end = self.start + cfg.patch_size
        self.norm = nn.RMSNorm(cfg.dit.hidden_size, eps=cfg.dit.rms_norm_eps)
        self.out_proj = make_linear(cfg.dit.hidden_size, cfg.feat_dim, bias=True, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("feat_decoder.estimator.decoder.norm.weight", absolute=True),
                "out_proj.weight": CheckpointBinding("feat_decoder.estimator.out_proj.weight", absolute=True),
                "out_proj.bias": CheckpointBinding("feat_decoder.estimator.out_proj.bias", absolute=True),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        x: Tensor,
        cfg_value: Tensor,
        dt_step: Tensor,
    ) -> Tensor:
        normed = self.norm(Slice(1, self.start, self.end)(hidden))
        velocity = transpose(self.out_proj(normed), (0, 2, 1))
        pos = Slice(0, 0, 1)(velocity)
        neg = Slice(0, 1, 2)(velocity)
        pos_flat = reshape(pos, (1, self.feat_dim * self.patch_size))
        neg_flat = reshape(neg, (1, self.feat_dim * self.patch_size))
        dot = reduce_sum(mul(pos_flat, neg_flat), dim=1, keepdim=True)
        sq = add(reduce_sum(mul(neg_flat, neg_flat), dim=1, keepdim=True), 1e-8)
        st_star = reshape(div(dot, sq), (1, 1, 1))
        neg_scaled = mul(neg, st_star)
        guided = add(neg_scaled, mul(cfg_value, sub(pos, neg_scaled)))
        return sub(x, mul(dt_step, guided))


class VoxCPM2DiTFinalize(nn.Model):
    """Transpose latent [1, C, P] to output [1, P, C]."""

    def forward(self, x: Tensor) -> Tensor:
        return transpose(x, (0, 2, 1))


def build_voxcpm2_dit(
    cfg: VoxCPM2CraftConfig,
    *,
    n_timesteps: int = 10,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    graph_name: str = "dit_10step",
) -> ComponentGraph:
    """Build fused 9-active-call (10-step) CFG-Zero* Flow Matching DiT graph."""
    if n_timesteps < 2:
        raise ValueError("n_timesteps must be at least 2")
    lm_h = cfg.base_lm.hidden_size
    seq_len = 3 + 2 * cfg.patch_size
    inputs = {
        "x": tir.TensorSpec((1, cfg.feat_dim, cfg.patch_size)),
        "lm_hidden": tir.TensorSpec((1, lm_h)),
        "residual_hidden": tir.TensorSpec((1, lm_h)),
        "cond": tir.TensorSpec((1, cfg.feat_dim, cfg.patch_size)),
        "cfg_value": tir.TensorSpec((1, 1, 1)),
    }
    outputs = {"pred_feat": tir.TensorSpec((1, cfg.patch_size, cfg.feat_dim))}

    builder = GraphBuilder(head_bits)
    graph = tir.GraphBuilder(inputs)
    x, lm_hidden, residual_hidden, cond, cfg_value = graph.inputs

    prep = builder.stage(VoxCPM2DiTPrepare(cfg, n_timesteps=n_timesteps, head_bits=head_bits), prefix="")
    mu_cfg, cond_cfg, time_conditions, dt_vals = graph.call(prep, lm_hidden, residual_hidden, cond, outputs=4)

    layers = builder.stage(
        VoxCPM2StaticLayer(
            cfg.dit,
            batch_size=2,
            seq_len=seq_len,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            rope_tag=f"dit.s{seq_len}",
            merge_qkv=attention_bits == ffn_bits == 8,
        ),
        prefix="feat_decoder.estimator.decoder.layers",
        indices=range(cfg.dit.num_hidden_layers),
    )
    step_exit = builder.stage(VoxCPM2DiTStepExit(cfg, head_bits=head_bits), prefix="")

    sample = x
    for step in range(n_timesteps - 1):
        step_entry = builder.stage(
            VoxCPM2DiTStepEntry(cfg, step=step, head_bits=head_bits), prefix="feat_decoder.estimator"
        )
        hidden, dt_step = graph.call(step_entry, sample, mu_cfg, time_conditions, cond_cfg, dt_vals, outputs=2)
        with graph.loop(cfg.dit.num_hidden_layers):
            hidden = graph.call(layers, hidden, outputs=(hidden,))
        sample = graph.call(step_exit, hidden, sample, cfg_value, dt_step)

    finalize = builder.stage(VoxCPM2DiTFinalize(), prefix="")
    pred_feat = graph.call(finalize, sample)
    return builder.finish(graph_name, "dit", graph.build({"pred_feat": pred_feat}), inputs, outputs)
