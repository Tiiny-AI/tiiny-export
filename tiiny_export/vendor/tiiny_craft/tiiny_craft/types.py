"""Tensor annotation shared by model declarations and execution adapters."""

from typing import TYPE_CHECKING, TypeAlias

import torch


if TYPE_CHECKING:
    from mlir_hmcc import ir

    Tensor: TypeAlias = torch.Tensor | ir.Value
else:
    try:
        from mlir_hmcc import ir as _ir

        Tensor: TypeAlias = torch.Tensor | _ir.Value
    except ImportError:
        Tensor: TypeAlias = torch.Tensor
