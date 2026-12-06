"""Floating channel-first pooling on the Session's selected device."""

import torch
from torch.nn import functional as F

from ...ops.pooling import _Pool2d
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(_Pool2d.__call__)
def execute_pool2d(context: Session, self, x: torch.Tensor) -> torch.Tensor:
    if self.kind == "average":
        return F.avg_pool2d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            ceil_mode=self.ceil_mode,
            count_include_pad=self.count_include_pad,
        )
    return F.max_pool2d(
        x, self.kernel_size, self.stride, self.padding, dilation=self.dilation, ceil_mode=self.ceil_mode
    )
