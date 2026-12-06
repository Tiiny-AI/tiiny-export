"""Deferred mathematical constants for the local Mamba2 SSD graph."""

from dataclasses import dataclass

import numpy as np

from tiiny_craft import quantize_ssfp_linear


@dataclass(frozen=True)
class Ones:
    size: int

    def build(self) -> np.ndarray:
        return np.ones((self.size,), np.float16)


@dataclass(frozen=True)
class Triangle:
    size: int = 64

    def build(self) -> np.ndarray:
        return np.tril(np.ones((self.size, self.size), np.float16))


@dataclass(frozen=True)
class CumulativeOperand:
    bits: int
    part: str

    def build(self) -> np.ndarray:
        payload = quantize_ssfp_linear(np.tril(np.ones((64, 64), np.float16)), bits=self.bits)
        return getattr(payload, self.part)
