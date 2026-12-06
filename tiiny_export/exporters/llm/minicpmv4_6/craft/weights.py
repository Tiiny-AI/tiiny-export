"""Offline builders for MiniCPM-V4.6 module-local RoPE and GDR constants."""

from dataclasses import dataclass

import numpy as np

from tiiny_craft import quantize_ssfp_linear
from tiiny_export.exporters.llm.minicpmv4_6.craft.model import MiniCPMV46CraftConfig


@dataclass(frozen=True)
class RopeTable:
    config: MiniCPMV46CraftConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        half = self.config.rotary_dim // 2
        inverse = self.config.rope_theta ** -(np.arange(half, dtype=np.float32) / half)
        frequencies = np.outer(np.arange(self.length, dtype=np.float32), inverse)
        angles = np.concatenate((frequencies, frequencies), axis=-1)
        return np.ascontiguousarray((np.cos(angles) if self.component == "cos" else np.sin(angles)).astype(np.float16))


@dataclass(frozen=True)
class Scalar:
    value: float

    def build(self) -> np.ndarray:
        return np.array([self.value], dtype=np.float16)


@dataclass(frozen=True)
class Triangle:
    diagonal: int

    def build(self) -> np.ndarray:
        return np.tril(np.ones((64, 64), dtype=np.float16), self.diagonal)


@dataclass(frozen=True)
class IdentityBatch:
    count: int

    def build(self) -> np.ndarray:
        return np.tile(np.eye(8, dtype=np.float16), (self.count, 1, 1))


@dataclass(frozen=True)
class CumulativeOperand:
    bits: int
    part: str

    def build(self) -> np.ndarray:
        payload = quantize_ssfp_linear(np.tril(np.ones((64, 64), dtype=np.float16)), bits=self.bits)
        return payload.mantissa if self.part == "mantissa" else payload.scale
