"""Explicit model-semantic spatial padding on the selected device."""

import torch
from torch.nn import functional as F

from ...ops.padding import Pad
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(Pad.__call__)
def execute_pad(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    mode = "replicate" if self.mode in ("edge", "replicate") else self.mode
    if mode == "constant":
        return F.pad(x, self.pads, mode=mode, value=self.value)
    return F.pad(x, self.pads, mode=mode)
