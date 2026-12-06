"""GPT-OSS weight/constant registrations, including fused expert tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from tiiny_craft.weights.registry import BindingRegistry, DerivedConstant
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
from tiiny_export.exporters.llm.gpt_oss.craft.model import (
    GptOssCraftConfig,
)


class _RopeConfig:
    def __init__(
        self,
        theta: float,
        head_dim: int,
        hidden_size: int,
        num_heads: int,
        max_positions: int,
        scaling: dict | None,
    ) -> None:
        self.rope_theta = theta
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.num_attention_heads = num_heads
        self.max_position_embeddings = max_positions
        self.partial_rotary_factor = 1.0
        self.rope_parameters = dict(scaling or {})

    def standardize_rope_params(self) -> dict:
        params = self.rope_parameters
        params.setdefault("rope_type", params.get("type", "default"))
        params.setdefault("rope_theta", self.rope_theta)
        params.setdefault("partial_rotary_factor", self.partial_rotary_factor)
        if params["rope_type"] in ("llama3", "yarn", "longrope"):
            params.setdefault("original_max_position_embeddings", self.max_position_embeddings)
        self.rope_parameters = params
        return params


@dataclass(frozen=True)
class RopeTable:
    config: GptOssCraftConfig
    length: int
    component: Literal["cos", "sin"]

    def build(self) -> np.ndarray:
        rope_scaling = self.config.rope_scaling
        rope_type = "default" if not rope_scaling else str(rope_scaling.get("rope_type", "default"))
        if rope_type in ROPE_INIT_FUNCTIONS:
            config = _RopeConfig(
                self.config.rope_theta,
                self.config.head_dim,
                self.config.hidden_size,
                self.config.num_attention_heads,
                self.config.max_position_embeddings,
                rope_scaling,
            )
            inv_freq, scaling = ROPE_INIT_FUNCTIONS[rope_type](config, device=torch.device("cpu"), seq_len=self.length)
        else:
            inv_freq = 1.0 / (
                self.config.rope_theta
                ** (torch.arange(0, self.config.head_dim, 2, dtype=torch.float32) / self.config.head_dim)
            )
            scaling = 1.0
        positions = torch.arange(self.length, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq.to(dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        value = emb.cos() if self.component == "cos" else emb.sin()
        return np.ascontiguousarray((value * scaling).to(dtype=torch.float16).numpy())


def build_registry(graph: Any) -> BindingRegistry:
    """Read explicit associations from the graph; model declarations own checkpoint transforms."""
    shape = (graph.context_length, graph.config.head_dim)
    return BindingRegistry.from_program(
        graph.build_program(),
        constants=(
            DerivedConstant("model.rotary.cos", shape, "float16", RopeTable(graph.config, graph.context_length, "cos")),
            DerivedConstant("model.rotary.sin", shape, "float16", RopeTable(graph.config, graph.context_length, "sin")),
        ),
    )


class GptOssWeightResolver(CraftWeightResolver):
    """Compatibility constructor; generic parameter bindings own all source transformations."""

    def __init__(
        self, model_dir: Any, registry: BindingRegistry, *, bits: int, cache_size: int = 8, cache_dir=None
    ) -> None:
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)
