"""Named, metadata-only checkpoint weights. Payload loading belongs to SDK export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..parameter_binding import CheckpointBinding
from ..types import Tensor


@dataclass(frozen=True)
class Weight:
    name: str
    shape: tuple[int, ...]
    dtype: Literal["float16", "int8"] = "float16"
    logical: str | None = None
    quantized: bool = False
    checkpoint_binding: CheckpointBinding | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("weight name must be a nonempty checkpoint initializer name")
        shape = tuple(self.shape)
        if not shape or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError("weight shape must contain positive static dimensions")
        if self.dtype not in ("float16", "int8"):
            raise ValueError("logical weights require float16 or int8 metadata")
        if self.dtype == "int8" and not self.quantized:
            raise ValueError("int8 weights must be declared as quantized operands")
        if self.logical is not None and (not isinstance(self.logical, str) or not self.logical.strip()):
            raise ValueError("logical weight name must be a nonempty string or None")
        object.__setattr__(self, "shape", shape)

    def capture(self) -> Tensor:
        from ..ops.constant import constant

        return constant(self)

    def to_manifest(self) -> dict[str, object]:
        result = {
            "key": self.logical or self.name,
            "checkpoint": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "kind": "weight",
        }
        if self.checkpoint_binding is not None:
            result["checkpoint_binding"] = self.checkpoint_binding.to_manifest()
            result["checkpoint"] = list(self.checkpoint_binding.sources)
        return result


@dataclass(frozen=True)
class LinearWeights:
    weight: Weight
    bias: Weight | None = None


@dataclass(frozen=True)
class ConvWeights:
    weight: Weight
    bias: Weight | None = None


class WeightRegistry:
    """Share logical identity across bucket builders; never store payloads or context-bound MLIR values."""

    def __init__(self) -> None:
        self._weights: dict[str, Weight] = {}

    def declare(self, name: str, shape: tuple[int, ...], *, dtype: Literal["float16"] = "float16") -> Weight:
        weight = Weight(name, shape, dtype)
        previous = self._weights.get(name)
        if previous is not None and previous != weight:
            raise ValueError(f"conflicting shape or dtype for checkpoint weight {name!r}")
        return self._weights.setdefault(name, weight)

    @property
    def weights(self) -> tuple[Weight, ...]:
        return tuple(self._weights.values())


def resolve_weight(value: Tensor | Weight) -> Tensor:
    return value.capture() if isinstance(value, Weight) else value
