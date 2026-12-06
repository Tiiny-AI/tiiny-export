"""Reference spatial interpolation on the Session device."""

import torch
from torch.nn import functional as F

from ...ops.resize import Resize2d
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(Resize2d.__call__)
def execute_resize2d(context: Session, operator: Resize2d, x: torch.Tensor) -> torch.Tensor:
    value = x.permute(0, 3, 1, 2) if operator.layout == "NHWC" else x
    result = F.interpolate(
        value,
        size=operator.size,
        mode=operator.mode,
        align_corners=operator.align_corners if operator.mode == "bilinear" else None,
    )
    return result.permute(0, 2, 3, 1) if operator.layout == "NHWC" else result
