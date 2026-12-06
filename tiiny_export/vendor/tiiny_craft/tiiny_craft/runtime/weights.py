"""Deferred references, materialization leases and residency accounting."""

from __future__ import annotations

import hashlib
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import tiiny_ir as tir
import torch

from ..constants import DerivedConstant


@runtime_checkable
class WeightReader(Protocol):
    constants: Mapping[str, DerivedConstant]

    def read_checkpoint(self, key: str) -> np.ndarray: ...


@dataclass(frozen=True)
class WeightRef:
    binding: tir.ConstantBinding
    builder: Callable[[], np.ndarray] | None = None


@dataclass
class _Lease:
    tensor: torch.Tensor
    users: int = 0
    resident: bool = False


class WeightStore:
    """Resolve tensors lazily, retaining device/dtype-specific copies on request.

    The byte budget bounds idle LRU entries. Resident entries and active leases
    are accounted separately; this is not an RSS or total device-memory limit.
    A provider supplies raw checkpoint reads and declared derived constants.
    A plain callable supplies raw source tensors. Binding plans execute here,
    so an already-transforming logical reader must not be passed in.
    """

    def __init__(self, reader: Callable[[str], np.ndarray] | WeightReader, *, cache_bytes: int = 0) -> None:
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        provider = isinstance(reader, WeightReader)
        self.reader = reader.read_checkpoint if provider else reader
        self.constants = reader.constants if provider else {}
        self.cache_bytes = cache_bytes
        self.cached_bytes = 0
        self.resident_bytes = 0
        self.active_bytes = 0
        self.peak_weight_bytes = 0
        self.reads: Counter[str] = Counter()
        self._cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._resident: dict[tuple, torch.Tensor] = {}
        self._active: dict[tuple, _Lease] = {}

    def reference(self, binding: tir.ConstantBinding) -> WeightRef:
        return WeightRef(binding)

    def _read_logical_source(self, key: str) -> np.ndarray:
        value = np.asarray(self.reader(key))
        # Checkpoint construction has the same floating accumulation policy as runtime math.
        return value.astype(np.float32) if value.dtype == np.float16 else value

    @contextmanager
    def acquire(
        self,
        reference: WeightRef,
        dtype: torch.dtype,
        *,
        logical: bool = False,
        device: str | torch.device = "cpu",
        resident: bool = False,
        storage_dtype: torch.dtype | None = None,
    ) -> Iterator[torch.Tensor]:
        binding = reference.binding
        checkpoint = None
        if logical and binding.recipe is not None:
            if "operand_binding" in dict(binding.recipe.attributes):
                from ..parameter_binding import OperandBinding

                checkpoint = OperandBinding.from_recipe(binding.recipe).checkpoint
            binding = tir.ConstantBinding(binding.recipe.source_key, binding.recipe.source_spec)
        elif binding.recipe is not None and binding.recipe.transform == "identity":
            from ..parameter_binding import OperandBinding

            checkpoint = OperandBinding.from_recipe(binding.recipe).checkpoint
        device = torch.device(device)
        if device.type == "cpu":
            device = torch.device("cpu")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        storage_dtype = dtype if storage_dtype is None else storage_dtype
        constant = self.constants.get(binding.key) if checkpoint is None else None
        recipe = constant.recipe() if constant is not None else reference.binding.recipe
        key = (binding.key, binding.spec, checkpoint or recipe, storage_dtype, device)
        lease = self._active.get(key)
        if lease is None:
            value = self._resident.pop(key, None)
            if value is not None:
                self.resident_bytes -= value.numel() * value.element_size()
                resident = True
            else:
                value = self._cache.pop(key, None)
                if value is not None:
                    self.cached_bytes -= value.numel() * value.element_size()
            if value is None:
                self.reads[binding.key] += 1
                array = np.asarray(
                    reference.builder()
                    if reference.builder is not None
                    else constant.build_logical()
                    if constant is not None
                    else checkpoint.evaluate(self._read_logical_source)
                    if checkpoint is not None
                    else self.reader(binding.key)
                )
                expected = np.dtype(binding.spec.dtype)
                compatible = (array.dtype.kind == expected.kind == "f") or array.dtype == expected
                if tuple(array.shape) != binding.spec.shape or not compatible:
                    raise ValueError(f"{binding.key}: reader returned an incompatible tensor")
                value = torch.from_numpy(array).to(device=device, dtype=storage_dtype)
                del array
            lease = self._active[key] = _Lease(value)
        lease.users += 1
        lease.resident |= resident
        value = lease.tensor
        size = value.numel() * value.element_size()
        active_size = size
        self.active_bytes += size
        try:
            compute = value.to(dtype=dtype)
            if compute is not value:
                extra_size = compute.numel() * compute.element_size()
                active_size += extra_size
                self.active_bytes += extra_size
            self.peak_weight_bytes = max(
                self.peak_weight_bytes, self.active_bytes + self.cached_bytes + self.resident_bytes
            )
            yield compute
        finally:
            self.active_bytes -= active_size
            lease.users -= 1
            if not lease.users:
                del self._active[key]
                if lease.resident:
                    self._retain(key, value, resident=True)
                else:
                    self._retain(key, value, resident=False)

    def _retain(self, key: tuple, value: torch.Tensor, *, resident: bool) -> None:
        size = value.numel() * value.element_size()
        if resident:
            self._resident[key] = value
            self.resident_bytes += size
        elif size <= self.cache_bytes:
            while self._cache and self.cached_bytes + size > self.cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self.cached_bytes -= evicted.numel() * evicted.element_size()
            self._cache[key] = value
            self.cached_bytes += size

    def literal(
        self, value: np.ndarray, *, device: torch.device, dtype: torch.dtype | None, resident: bool
    ) -> torch.Tensor:
        data = np.ascontiguousarray(value).reshape(value.shape)
        key = ("literal", value.shape, value.dtype.str, hashlib.sha256(data.tobytes()).digest(), device, dtype)
        result = self._resident.get(key)
        if result is not None:
            return result
        result = self._cache.pop(key, None)
        if result is not None:
            self.cached_bytes -= result.numel() * result.element_size()
        else:
            result = torch.from_numpy(data.copy()).to(device=device, dtype=dtype)
        self._retain(key, result, resident=resident)
        self.peak_weight_bytes = max(
            self.peak_weight_bytes, self.active_bytes + self.cached_bytes + self.resident_bytes
        )
        return result

    def clear(self) -> None:
        self._cache.clear()
        self._resident.clear()
        self.cached_bytes = 0
        self.resident_bytes = 0
