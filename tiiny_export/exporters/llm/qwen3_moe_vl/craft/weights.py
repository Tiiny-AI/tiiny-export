"""Offline full-width M-RoPE tables; checkpoint weights use explicit parameter bindings."""

from dataclasses import dataclass

import numpy as np

from .model import Qwen3MoEVLCraftConfig


@dataclass(frozen=True)
class RopeTable:
    config: Qwen3MoEVLCraftConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        half = self.config.head_dim // 2
        inverse = 1.0 / (self.config.rope_theta ** (np.arange(half, dtype=np.float32) / half))
        angles = np.outer(np.arange(self.length, dtype=np.float32), inverse)
        angles = np.concatenate((angles, angles), axis=-1)
        return np.ascontiguousarray((np.cos(angles) if self.component == "cos" else np.sin(angles)).astype(np.float16))


@dataclass(frozen=True)
class MropeMask:
    config: Qwen3MoEVLCraftConfig
    axis: int

    def build(self) -> np.ndarray:
        half = self.config.head_dim // 2
        owners = np.zeros(half, dtype=np.int32)
        owners[1 : min(3 * self.config.mrope_section[1], half) : 3] = 1
        owners[2 : min(3 * self.config.mrope_section[2], half) : 3] = 2
        mask = (owners == self.axis).astype(np.float16)
        return np.concatenate((mask, mask))
