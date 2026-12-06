"""Ministral3 weight/constant registrations for one craft graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.llm.ministral3.craft.model import (
    Ministral3CraftConfig,
)


class _RopeConfig:
    def __init__(
        self, theta: float, head_dim: int, hidden_size: int, num_heads: int, max_positions: int, scaling: dict | None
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
    config: Ministral3CraftConfig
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


@dataclass(frozen=True)
class QueryScaleTable:
    length: int
    beta: float
    original_positions: int

    def build(self) -> np.ndarray:
        positions = torch.arange(self.length, dtype=torch.float32)
        scale = 1 + self.beta * torch.log1p(torch.floor(positions / self.original_positions))
        return np.ascontiguousarray(scale[:, None].to(torch.float16).numpy())


def build_registry(graph: Any) -> BindingRegistry:
    """Use recipes collected from the graph's module declarations."""
    return graph.weight_registry()
