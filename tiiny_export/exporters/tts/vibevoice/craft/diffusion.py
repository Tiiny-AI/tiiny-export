"""Fused CFG + DPM-Solver++ midpoint diffusion sampler in native Craft for VibeVoice."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    QuantizationPolicy,
    RMSNorm,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    mul,
    nn,
    reshape,
    silu,
    sub,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .config import VibeVoiceDiffusionConfig


HEAD_RESIDUAL_DIVISOR = 16.0


@dataclass(frozen=True)
class _OnesVector:
    """Host-derived all-ones FP16 vector for affine-free RMSNorm."""

    size: int

    def build(self) -> np.ndarray:
        return np.ones((self.size,), dtype=np.float16)


def _timestep_embedding(timesteps):
    import torch

    frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=timesteps.device).float() / 128)
    phase = timesteps.float()[:, None] * frequencies[None]
    return torch.cat((phase.cos(), phase.sin()), dim=-1).half()


def _diffusion_schedule(scheduler, steps: int):
    """Freeze deterministic v-prediction DPM-Solver++ midpoint coefficients in FP32."""
    import torch

    config = scheduler.config
    if (
        config.algorithm_type != "dpmsolver++"
        or config.prediction_type != "v_prediction"
        or config.solver_order != 2
        or config.solver_type != "midpoint"
        or config.thresholding
        or config.use_flow_sigmas
    ):
        raise ValueError("Fused diffusion requires deterministic v-prediction DPM-Solver++ midpoint order 2")
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= config.num_train_timesteps:
        raise ValueError("Invalid diffusion step count")
    scheduler.set_timesteps(steps)
    coefficients = []
    for index in range(steps):
        alpha_s, sigma_s = scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[index])
        alpha_t, sigma_t = scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[index + 1])
        lambda_s = alpha_s.log() - sigma_s.log()
        h = alpha_t.log() - sigma_t.log() - lambda_s
        first_order = index == 0 or (
            index == steps - 1
            and (
                config.euler_at_final
                or (config.lower_order_final and steps < 15)
                or config.final_sigmas_type == "zero"
            )
        )
        coefficient = dict(
            alpha_s=alpha_s,
            sigma_s=sigma_s,
            ratio=sigma_t / sigma_s,
            factor=alpha_t * (torch.exp(-h) - 1.0),
        )
        if not first_order:
            alpha_prev, sigma_prev = scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[index - 1])
            h_previous = lambda_s - (alpha_prev.log() - sigma_prev.log())
            coefficient["derivative"] = 1.0 / (h_previous / h)
        coefficients.append(coefficient)
    return scheduler.timesteps.clone(), coefficients


@dataclass(frozen=True)
class _VibeVoiceDiffusionTable:
    """Host-derived DPM-Solver++ midpoint step timesteps or solver coefficients in FP16."""

    scheduler_config: tuple[tuple[str, Any], ...]
    steps: int
    latent_size: int
    kind: str  # "time" | "coeff"

    def build(self) -> np.ndarray:
        from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler

        config = dict(self.scheduler_config)
        if config.pop("scheduler_class", None) != "DPMSolverMultistepScheduler":
            raise ValueError("Unsupported VibeVoice diffusion scheduler")
        config.pop("num_inference_steps", None)
        scheduler = DPMSolverMultistepScheduler(**config)
        timesteps, coefficients = _diffusion_schedule(scheduler, self.steps)
        if self.kind == "time":
            rows = [_timestep_embedding(timesteps[i : i + 1]).repeat(2, 1).numpy() for i in range(self.steps)]
            return np.ascontiguousarray(np.stack(rows, axis=0).astype(np.float16))
        if self.kind == "coeff":
            coeff_rows: list[np.ndarray] = []
            for coeff in coefficients:
                factor = float(coeff["factor"])
                deriv = float(coeff.get("derivative", 0.0))
                half_factor = 0.5 * factor if "derivative" in coeff else 0.0
                vals = (
                    float(coeff["alpha_s"]),
                    float(coeff["sigma_s"]),
                    float(coeff["ratio"]),
                    factor,
                    deriv,
                    half_factor,
                )
                step_arr = np.stack(
                    [np.full((1, self.latent_size), val, dtype=np.float16) for val in vals],
                    axis=0,
                )
                coeff_rows.append(step_arr)
            return np.ascontiguousarray(np.stack(coeff_rows, axis=0))
        raise ValueError(f"Unsupported diffusion table kind: {self.kind!r}")


def _diffusion_linear(in_features: int, out_features: int, *, bits: int) -> nn.Linear:
    # SEFP8 rounding in the batched modulation propagates through every solver step.
    # Protect the INT8 sampler's Linear inputs while retaining its SSFP weight packing.
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=16 if bits == 8 else 8))
    return nn.Linear(in_features, out_features, bias=False, bits=bits, precision=precision)


class VibeVoiceDiffusionPrepare(nn.Model):
    """Batch the conditional and unconditional branches for all solver steps."""

    def __init__(self, cfg: VibeVoiceDiffusionConfig, *, steps: int, bits: int) -> None:
        sched_items = tuple(sorted(cfg.scheduler_config.items()))
        self.time_table = DerivedConstant(
            f"vibevoice.diffusion.time.s{steps}.f{cfg.frequency_embedding_size}",
            (steps, 2, cfg.frequency_embedding_size),
            "float16",
            _VibeVoiceDiffusionTable(sched_items, steps, cfg.latent_size, "time"),
        )
        self.coeff_table = DerivedConstant(
            f"vibevoice.diffusion.coeff.s{steps}.l{cfg.latent_size}",
            (steps, 6, 1, cfg.latent_size),
            "float16",
            _VibeVoiceDiffusionTable(sched_items, steps, cfg.latent_size, "coeff"),
        )

        h = cfg.hidden_size
        self.steps = steps
        self.hidden_size = h
        self.frequency_size = cfg.frequency_embedding_size
        self.latent_size = cfg.latent_size
        self.cond_proj = _diffusion_linear(h, h, bits=bits)
        self.mlp_0 = _diffusion_linear(self.frequency_size, h, bits=bits)
        self.mlp_2 = _diffusion_linear(h, h, bits=bits)
        self.ada_linear = _diffusion_linear(h, 2 * h, bits=bits)
        self.set_checkpoint_bindings(
            {
                "mlp_0.weight": CheckpointBinding("t_embedder.mlp.0.weight"),
                "mlp_2.weight": CheckpointBinding("t_embedder.mlp.2.weight"),
                "ada_linear.weight": CheckpointBinding("final_layer.adaLN_modulation.1.weight"),
            }
        )

    def forward(self, condition: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        time = reshape(self.time_table.value(), (2 * self.steps, self.frequency_size))
        time_hidden = self.mlp_2(silu(self.mlp_0(time)))
        time_hidden = reshape(time_hidden, (self.steps, 2, self.hidden_size))
        cond = reshape(self.cond_proj(condition), (1, 2, self.hidden_size))
        activated = reshape(silu(add(cond, time_hidden)), (2 * self.steps, self.hidden_size))
        # Keep the six coefficients in one contiguous row for a direct per-step view.
        coeffs = reshape(self.coeff_table.value(), (self.steps, 6 * self.latent_size))
        return activated, self.ada_linear(activated), coeffs


class VibeVoiceDiffusionModulation(nn.Model):
    """Project the condition for every timestep together, once per head layer."""

    def __init__(self, cfg: VibeVoiceDiffusionConfig, *, bits: int) -> None:
        self.ada_linear = _diffusion_linear(cfg.hidden_size, 3 * cfg.hidden_size, bits=bits)
        self.set_checkpoint_bindings({"ada_linear.weight": CheckpointBinding("adaLN_modulation.1.weight")})

    def forward(self, condition: Tensor) -> Tensor:
        return self.ada_linear(condition)


class VibeVoiceDiffusionStepEntry(nn.Model):
    """Project each new sample for the conditional and unconditional branches."""

    def __init__(self, cfg: VibeVoiceDiffusionConfig, *, bits: int) -> None:
        self.noisy_images_proj = _diffusion_linear(cfg.latent_size, cfg.hidden_size, bits=bits)
        self.set_checkpoint_bindings(
            {
                "noisy_images_proj.weight": CheckpointBinding(
                    "noisy_images_proj.weight",
                    (TensorTransform.scale(1.0 / HEAD_RESIDUAL_DIVISOR),),
                ),
            }
        )

    def forward(self, sample: Tensor) -> Tensor:
        return self.noisy_images_proj(concat((sample, sample), dim=0))


class VibeVoiceDiffusionHeadLayer(nn.Model):
    """Single AdaRMSNorm + SwiGLU FFN diffusion head block with baked residual scaling."""

    def __init__(self, cfg: VibeVoiceDiffusionConfig, *, bits: int) -> None:
        h = cfg.hidden_size
        ffn_dim = cfg.ffn_dim
        self.hidden_size = h
        self.norm = nn.RMSNorm(h, eps=cfg.rms_norm_eps / (HEAD_RESIDUAL_DIVISOR**2))
        self.gate_proj = _diffusion_linear(h, ffn_dim, bits=bits)
        self.up_proj = _diffusion_linear(h, ffn_dim, bits=bits)
        self.down_proj = _diffusion_linear(ffn_dim, h, bits=bits)
        self.set_checkpoint_bindings(
            {
                "gate_proj.weight": CheckpointBinding("ffn.gate_proj.weight"),
                "up_proj.weight": CheckpointBinding("ffn.up_proj.weight"),
                "down_proj.weight": CheckpointBinding(
                    "ffn.down_proj.weight",
                    (TensorTransform.scale(1.0 / HEAD_RESIDUAL_DIVISOR),),
                ),
            }
        )

    def forward(self, x: Tensor, modulation: Tensor) -> Tensor:
        h = self.hidden_size
        shift = Slice(1, 0, h)(modulation)
        scale = Slice(1, h, 2 * h)(modulation)
        gate = Slice(1, 2 * h, 3 * h)(modulation)
        modulated = add(mul(self.norm(x), add(scale, 1.0)), shift)
        ffn_out = self.down_proj(mul(silu(self.gate_proj(modulated)), self.up_proj(modulated)))
        return add(x, mul(gate, ffn_out))


class VibeVoiceDiffusionStepExit(nn.Model):
    """Shared final layer projection, CFG guidance combination, and DPM++ midpoint update."""

    def __init__(self, cfg: VibeVoiceDiffusionConfig, *, bits: int) -> None:
        h = cfg.hidden_size
        self.hidden_size = h
        self.latent_size = cfg.latent_size
        self.norm_eps = cfg.rms_norm_eps / (HEAD_RESIDUAL_DIVISOR**2)
        self.norm_final = RMSNorm(h, eps=self.norm_eps)
        self.norm_ones = DerivedConstant(f"vibevoice.diffusion.norm_ones.{h}", (h,), "float16", _OnesVector(h))
        self.linear = _diffusion_linear(h, cfg.latent_size, bits=bits)
        self.set_checkpoint_bindings(
            {
                "linear.weight": CheckpointBinding("final_layer.linear.weight"),
            }
        )

    def forward(
        self,
        x: Tensor,
        modulation: Tensor,
        sample: Tensor,
        previous_x0: Tensor,
        guidance_scale: Tensor,
        c_step: Tensor,
    ) -> tuple[Tensor, Tensor]:
        h = self.hidden_size
        shift = Slice(1, 0, h)(modulation)
        scale = Slice(1, h, 2 * h)(modulation)
        normed = self.norm_final(x, self.norm_ones.value())
        prediction = self.linear(add(mul(normed, add(scale, 1.0)), shift))

        positive = Slice(0, 0, 1)(prediction)
        negative = Slice(0, 1, 2)(prediction)
        guided = add(negative, mul(sub(positive, negative), guidance_scale))

        c_step = reshape(c_step, (6, 1, self.latent_size))
        alpha_s = Slice(0, 0, 1)(c_step)
        sigma_s = Slice(0, 1, 2)(c_step)
        ratio = Slice(0, 2, 3)(c_step)
        factor = Slice(0, 3, 4)(c_step)
        derivative = Slice(0, 4, 5)(c_step)
        half_factor = Slice(0, 5, 6)(c_step)

        alpha_s_2d = reshape(alpha_s, (1, self.latent_size))
        sigma_s_2d = reshape(sigma_s, (1, self.latent_size))
        ratio_2d = reshape(ratio, (1, self.latent_size))
        factor_2d = reshape(factor, (1, self.latent_size))
        deriv_2d = reshape(derivative, (1, self.latent_size))
        half_factor_2d = reshape(half_factor, (1, self.latent_size))

        x0 = sub(mul(alpha_s_2d, sample), mul(sigma_s_2d, guided))
        next_sample = sub(mul(ratio_2d, sample), mul(factor_2d, x0))
        correction = mul(half_factor_2d, mul(deriv_2d, sub(x0, previous_x0)))
        return sub(next_sample, correction), x0


def build_vibevoice_diffusion_sampler(
    cfg: VibeVoiceDiffusionConfig,
    *,
    steps: int,
    bits: int = 8,
    component: str = "diffusion_sampler",
    graph_name: str | None = None,
    checkpoint_prefix: str = "model.prediction_head",
) -> ComponentGraph:
    """Build fused unrolled CFG + DPM-Solver++ midpoint diffusion sampler graph."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    latent_size = cfg.latent_size
    inputs = {
        "noise": tir.TensorSpec((1, latent_size)),
        "condition": tir.TensorSpec((2, cfg.hidden_size)),
        "guidance_scale": tir.TensorSpec((1, latent_size)),
    }
    outputs = {"output": tir.TensorSpec((1, latent_size))}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    noise, condition, guidance_scale = graph.inputs

    prep_stage = builder.stage(VibeVoiceDiffusionPrepare(cfg, steps=steps, bits=bits), prefix=checkpoint_prefix)
    h = cfg.hidden_size
    rows = 2 * steps
    final_modulation = graph.buffer(tir.TensorSpec((rows, 2 * h)))
    coeffs = graph.buffer(tir.TensorSpec((steps, 6 * latent_size)))
    activated, _, _ = graph.call(
        prep_stage,
        condition,
        outputs=(
            "activated",
            graph.view(final_modulation, (rows, 2 * h), axis=0),
            graph.view(coeffs, (steps, 6 * latent_size), axis=0),
        ),
    )
    # Each layer owns [step, CFG branch, shift/scale/gate]. Store both branches together.
    modulations = graph.buffer(tir.TensorSpec((cfg.head_layers * rows, 3 * h)))
    projection = builder.stage(
        VibeVoiceDiffusionModulation(cfg, bits=bits),
        prefix=f"{checkpoint_prefix}.layers",
        indices=range(cfg.head_layers),
    )
    with graph.loop(cfg.head_layers) as layer:
        table = graph.view(modulations, (rows, 3 * h), index=layer, axis=0)
        graph.call(projection, activated, outputs=(table,))

    step_entry = builder.stage(VibeVoiceDiffusionStepEntry(cfg, bits=bits), prefix=checkpoint_prefix)
    head_layers = builder.stage(
        VibeVoiceDiffusionHeadLayer(cfg, bits=bits),
        prefix=f"{checkpoint_prefix}.layers",
        indices=range(cfg.head_layers),
    )
    step_exit = builder.stage(VibeVoiceDiffusionStepExit(cfg, bits=bits), prefix=checkpoint_prefix)

    sample = noise
    previous_x0 = noise
    for step in range(steps):
        x = graph.call(step_entry, sample)
        with graph.loop(cfg.head_layers) as layer:
            modulation = graph.view(modulations, (2, 3 * h), index=layer, axis=0, step=rows, offset=2 * step)
            x = graph.call(head_layers, x, modulation, outputs=(x,))
        final_step = graph.view(final_modulation, (2, 2 * h), offset=2 * step, axis=0)
        c_step = graph.view(coeffs, (1, 6 * latent_size), offset=step, axis=0)
        sample, previous_x0 = graph.call(
            step_exit, x, final_step, sample, previous_x0, guidance_scale, c_step, outputs=2
        )

    resolved_name = graph_name or f"{component}_{steps}"
    return builder.finish(resolved_name, component, graph.build({"output": sample}), inputs, outputs)
