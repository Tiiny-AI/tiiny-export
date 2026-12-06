"""Torch reference kernel for GridSample."""

import torch
from torch.nn import functional as F

from ...ops.grid_sample import GridSample
from ...runtime.dispatch import register
from ...runtime.session import Session


@register(GridSample.__call__)
def execute_grid_sample(
    context: Session,
    self: GridSample,
    input: torch.Tensor,
    grid: torch.Tensor,
) -> torch.Tensor:
    del context
    if input.ndim != 4 or grid.ndim != 4:
        raise ValueError("GridSample requires NCHW input and [N,Hout,Wout,2] grid; 3D sampling is not implemented")
    if input.shape[0] != grid.shape[0] or grid.shape[-1] != 2:
        raise ValueError("GridSample requires equal input/grid batch and exactly two grid coordinates")
    if input.dtype == torch.float16 and input.device.type == "cpu":
        return F.grid_sample(
            input.float(),
            grid.float(),
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=bool(self.align_corners),
        ).to(input.dtype)
    return F.grid_sample(
        input,
        grid,
        mode=self.mode,
        padding_mode=self.padding_mode,
        align_corners=bool(self.align_corners),
    )
