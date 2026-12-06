"""Torch tensor materialization, separate from model math and checkpoint naming."""

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import tiiny_ir as tir
import torch

from ..parameter_binding import CheckpointBinding, OperandBinding
from ..weights.specs import Weight
from .weights import WeightRef, WeightStore


class Materializer:
    def __init__(
        self,
        weights: WeightStore,
        *,
        device: torch.device,
        dtype: torch.dtype | None,
        resident: bool,
        weight_dtype: torch.dtype | None,
    ) -> None:
        self.weights = weights
        self.device = device
        self.dtype = dtype
        self.resident = resident
        self.weight_dtype = weight_dtype

    @contextmanager
    def acquire(
        self, value: WeightRef | torch.Tensor | Weight, dtype: torch.dtype, *, logical: bool = False
    ) -> Iterator[torch.Tensor]:
        if isinstance(value, Weight):
            spec = tir.TensorSpec(value.shape, value.dtype)
            checkpoint = value.checkpoint_binding or CheckpointBinding(value.name, absolute=True)
            name = value.logical or value.name
            operand = OperandBinding(name, name, spec, spec, checkpoint)
            value = WeightRef(tir.ConstantBinding(name, spec, operand.recipe()))
        if isinstance(value, torch.Tensor):
            if value.device != self.device:
                raise ValueError("operator tensors must already be on the Session device")
            yield value.to(dtype=dtype)
            return
        with self.weights.acquire(
            value,
            dtype,
            logical=logical,
            device=self.device,
            resident=self.resident,
            storage_dtype=self.weight_dtype if logical else None,
        ) as tensor:
            yield tensor

    def literal(self, value: np.ndarray) -> torch.Tensor:
        dtype = self.dtype if value.dtype.kind == "f" else None
        return self.weights.literal(value, device=self.device, dtype=dtype, resident=self.resident)
