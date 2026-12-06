"""Model-local full-width Gemma4 RoPE and fixed normalization constants."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .model import LayerConfig


@dataclass(frozen=True)
class Ones:
    width: int

    def build(self):
        return np.ones(self.width, dtype=np.float16)


@dataclass(frozen=True)
class RopeTable:
    layer: LayerConfig
    length: int
    component: Literal["cos", "sin"]

    def build(self):
        width = self.layer.head_dim
        inverse = 1 / (self.layer.rope_theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
        if self.layer.rope_type == "proportional":
            rotated = int(self.layer.rotary_factor * width // 2)
            inverse[rotated:] = 0
            inverse /= self.layer.rope_factor
        frequencies = torch.outer(torch.arange(self.length, dtype=torch.float32), inverse)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        values = angles.cos() if self.component == "cos" else angles.sin()
        return np.ascontiguousarray(values.numpy())
