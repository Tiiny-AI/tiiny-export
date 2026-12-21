"""Qwen4-MoE craft weights and mRoPE/GDN/Hyper-Connection/PLE constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from tiiny_craft import quantize_ssfp_linear
from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
from tiiny_export.exporters.llm.qwen4_moe.craft.model import Qwen4MoeCraftConfig


class Qwen4MoeWeightResolver(CraftWeightResolver):
    """Resolve Qwen4-MoE parameter construction plans declared beside the modules."""


@dataclass(frozen=True)
class RopeTable:
    config: Qwen4MoeCraftConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        c = self.config
        half = c.rotary_dim // 2
        inv_freq = 1.0 / (c.rope_theta ** (np.arange(0, half, dtype=np.float32) / half))
        positions = np.arange(self.length, dtype=np.float32)
        freqs = np.outer(positions, inv_freq)
        emb = np.concatenate((freqs, freqs), axis=-1)
        value = np.cos(emb) if self.component == "cos" else np.sin(emb)
        return np.ascontiguousarray(value.astype(np.float16))


def _mrope_masks(section: tuple[int, int, int], rotary_dim: int) -> tuple[np.ndarray, ...]:
    half = rotary_dim // 2
    masks = [np.zeros(half, dtype=np.float16) for _ in range(3)]
    for axis, count in enumerate(section):
        masks[axis][axis::3][:count] = 1.0
    return tuple(np.concatenate((mask, mask)).astype(np.float16) for mask in masks)


@dataclass(frozen=True, eq=False)
class _ArrayBuilder:
    _value: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "_value", np.ascontiguousarray(self._value))

    def build(self) -> np.ndarray:
        return self._value


def _constant(value: np.ndarray) -> _ArrayBuilder:
    return _ArrayBuilder(value)


@dataclass(frozen=True)
class ActivationTable:
    """Reproduce the ONNX path's cached-v2 LUT values, scales and native endpoint order."""

    _CUTS = {
        "silu": (
            -20.359375,
            -17.0,
            -4.21484375,
            -0.25830078125,
            -0.0081329345703125,
            -0.0003147125244140625,
            0.00749969482421875,
            0.4765625,
            5.359375,
            133.375,
            65504.0,
        ),
        "sigmoid": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.3203125,
            -4.59375,
            -2.890625,
            -1.2880859375,
            2.068359375,
            8.6484375,
            65504.0,
        ),
        "softplus": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.31640625,
            -4.58984375,
            -2.8828125,
            -1.0712890625,
            0.921875,
            5.5234375,
            65504.0,
        ),
        "exp": (
            -17.609375,
            -15.1484375,
            -7.984375,
            -4.640625,
            -2.265625,
            -0.265625,
            1.7333984375,
            3.708984375,
            7.10546875,
            10.9296875,
            11.0859375,
        ),
    }

    kind: str

    def __post_init__(self) -> None:
        if self.kind not in self._CUTS:
            raise ValueError(f"unsupported Qwen4-MoE activation: {self.kind}")

    def build(self) -> np.ndarray:
        cuts = torch.tensor(self._CUTS[self.kind], dtype=torch.float32, device="cpu")
        samples = torch.cat(
            [
                *(
                    torch.linspace(start, end, 33, dtype=torch.float32, device="cpu")[:-1]
                    for start, end in zip(cuts[1:9], cuts[2:10])
                ),
                cuts[[9, 10, 0]],
            ]
        )
        operation = {
            "silu": functional.silu,
            "sigmoid": torch.sigmoid,
            "softplus": functional.softplus,
            "exp": torch.exp,
        }[self.kind]
        values = operation(samples).clamp(-65504, 65504).to(torch.float16)
        scales = torch.tensor([1] + [32] * 8 + [1], dtype=torch.float32, device="cpu") / cuts.diff()
        scales = scales.clamp(2**-16, 2**15).to(torch.float16)
        return torch.cat((values, scales, cuts.to(torch.float16))).numpy()


def register_constants(graph: Any, registry: BindingRegistry) -> None:
    config: Qwen4MoeCraftConfig = graph.config
    precision = graph.precision

    for kind in ("silu", "sigmoid", "softplus"):
        registry.register_constant(
            f"model.activation.{kind}",
            shape=(280,),
            dtype="float16",
            builder=ActivationTable(kind),
        )
    if graph.sequence_length != 1:
        registry.register_constant(
            "model.activation.exp",
            shape=(280,),
            dtype="float16",
            builder=ActivationTable("exp"),
        )

    rotary = (graph.context_length, config.rotary_dim)
    registry.register_constant(
        "model.rotary.cos", shape=rotary, dtype="float16", builder=RopeTable(config, graph.context_length, "cos")
    )
    registry.register_constant(
        "model.rotary.sin", shape=rotary, dtype="float16", builder=RopeTable(config, graph.context_length, "sin")
    )
    mt, mh, mw = _mrope_masks(config.mrope_section, config.rotary_dim)
    for name, value in (("mask_t", mt), ("mask_h", mh), ("mask_w", mw)):
        registry.register_constant(
            f"model.rotary.{name}", shape=(config.rotary_dim,), dtype="float16", builder=_constant(value)
        )

    if graph.sequence_length > 1:
        cumsum = quantize_ssfp_linear(
            np.tril(np.ones((64, 64), dtype=np.float16)),
            bits=precision.attention_weights,
        )
        for field, value in (("mantissa", cumsum.mantissa), ("scale", cumsum.scale)):
            registry.register_constant(
                f"model.gdn.cumsum.{field}",
                shape=value.shape,
                dtype=str(value.dtype),
                builder=_constant(value),
            )
        registry.register_constant(
            "model.gdn.mask_incl",
            shape=(64, 64),
            dtype="float16",
            builder=_constant(np.tril(np.ones((64, 64), dtype=np.float16))),
        )
        registry.register_constant(
            "model.gdn.mask_strict",
            shape=(64, 64),
            dtype="float16",
            builder=_constant(np.tril(np.ones((64, 64), dtype=np.float16), -1)),
        )
        eye_count = config.linear_num_value_heads * (graph.sequence_length // 64) * 8
        eye = np.tile(np.eye(8, dtype=np.float16), (eye_count, 1, 1))
        registry.register_constant("model.gdn.eye8", shape=(eye_count, 8, 8), dtype="float16", builder=_constant(eye))

    chunk_scale = np.array([1.0 / np.sqrt(config.linear_key_head_dim)], dtype=np.float16)
    registry.register_constant("model.gdn.chunk_scale", shape=(1,), dtype="float16", builder=_constant(chunk_scale))
    registry.register_constant(
        "model.gdn.minus_one", shape=(1,), dtype="float16", builder=_constant(np.array([-1.0], dtype=np.float16))
    )

    # Hyper-connection constants
    registry.register_constant(
        "model.hc.inv_count",
        shape=(1,),
        dtype="float16",
        builder=_constant(np.array([1.0 / config.hc_count], dtype=np.float16)),
    )
    registry.register_constant(
        "model.hc.two",
        shape=(1,),
        dtype="float16",
        builder=_constant(np.array([2.0], dtype=np.float16)),
    )

    # PLE scaling constant
    if config.ple_layer_idx is not None:
        registry.register_constant(
            "model.ple.inv_sqrt_d",
            shape=(1,),
            dtype="float16",
            builder=_constant(np.array([1.0 / np.sqrt(config.hidden_size)], dtype=np.float16)),
        )
