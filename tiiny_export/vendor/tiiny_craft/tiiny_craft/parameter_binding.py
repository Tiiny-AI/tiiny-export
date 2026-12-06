"""Parameter binding: checkpoint construction plans and backend operand associations."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import tiiny_ir as tir


@dataclass(frozen=True)
class TensorTransform:
    """A serializable tensor operation, independent of Python function identities."""

    operation: Literal[
        "slice", "transpose", "stack", "concat", "reshape", "add", "take", "narrow", "pad", "scale", "exp"
    ]
    arguments: tuple[int | float, ...]

    def __post_init__(self) -> None:
        arities = {"slice": 3, "stack": 1, "concat": 1, "add": 1, "narrow": 3, "pad": 3, "scale": 1, "exp": 0}
        if self.operation not in (*arities, "transpose", "reshape", "take"):
            raise ValueError("unknown or empty checkpoint tensor transform")
        if self.operation == "scale":
            if len(self.arguments) != 1 or type(self.arguments[0]) not in (int, float):
                raise TypeError("checkpoint scale requires one finite real factor")
            if not math.isfinite(self.arguments[0]):
                raise ValueError("checkpoint scale requires one finite real factor")
        elif any(type(value) is not int for value in self.arguments):
            raise TypeError("checkpoint transform arguments must be integers")
        if not self.arguments and self.operation != "exp":
            raise ValueError("unknown or empty checkpoint tensor transform")
        if self.operation in arities and len(self.arguments) != arities[self.operation]:
            raise ValueError("incorrect checkpoint transform argument count")
        if self.operation == "slice" and self.arguments[2] < 1:
            raise ValueError("checkpoint slice requires a positive stride")
        if self.operation == "take" and (len(self.arguments) < 2 or min(self.arguments[1:]) < 0):
            raise ValueError("checkpoint take requires nonnegative indices")
        if self.operation == "narrow" and (self.arguments[1] < 0 or self.arguments[2] < 1):
            raise ValueError("checkpoint narrow requires a nonnegative start and positive length")
        if self.operation == "pad" and min(self.arguments[1:]) < 0:
            raise ValueError("checkpoint padding must be nonnegative")

    @classmethod
    def select(cls, *, axis: int, start: int, step: int = 1) -> TensorTransform:
        return cls("slice", (axis, start, step))

    @classmethod
    def transpose(cls, *axes: int) -> TensorTransform:
        return cls("transpose", tuple(axes))

    @classmethod
    def narrow(cls, *, axis: int, start: int, length: int) -> TensorTransform:
        return cls("narrow", (axis, start, length))

    @classmethod
    def pad(cls, *, axis: int, before: int = 0, after: int = 0) -> TensorTransform:
        return cls("pad", (axis, before, after))

    @classmethod
    def scale(cls, factor: float) -> TensorTransform:
        return cls("scale", (factor,))

    @classmethod
    def exp(cls) -> TensorTransform:
        return cls("exp", ())

    @classmethod
    def take(cls, *, axis: int, indices: tuple[int, ...]) -> TensorTransform:
        """Select static source indices at materialization, without runtime graph work."""
        return cls("take", (axis, *indices))

    @classmethod
    def stack(cls, axis: int = 0) -> TensorTransform:
        return cls("stack", (axis,))

    @classmethod
    def add(cls, value: int) -> TensorTransform:
        return cls("add", (value,))

    def apply(self, value: np.ndarray | tuple[np.ndarray, ...]) -> np.ndarray:
        if self.operation in ("stack", "concat"):
            if not isinstance(value, tuple):
                raise ValueError("stack/concat requires multiple checkpoint sources")
            operation = np.stack if self.operation == "stack" else np.concatenate
            return operation(value, axis=self.arguments[0])
        if isinstance(value, tuple):
            raise ValueError("multiple checkpoint sources require an explicit stack or concat")
        if self.operation in ("add", "scale", "exp"):
            if value.dtype.kind != "f":
                raise TypeError("arithmetic checkpoint transforms require floating tensors")
            compute_dtype = np.result_type(value.dtype, np.float32)
            source = value.astype(compute_dtype)
            if self.operation == "add":
                result = source + self.arguments[0]
            elif self.operation == "scale":
                result = source * self.arguments[0]
            else:
                result = np.exp(source)
            return result.astype(value.dtype)
        if self.operation in ("narrow", "pad"):
            axis, start, length = self.arguments
            if not -value.ndim <= axis < value.ndim:
                raise ValueError(f"checkpoint {self.operation} axis is out of range")
            if self.operation == "pad":
                widths = [(0, 0)] * value.ndim
                widths[axis] = (start, length)
                return np.pad(value, widths)
            if start + length > value.shape[axis]:
                raise ValueError("checkpoint narrow range exceeds source dimension")
            slices = [slice(None)] * value.ndim
            slices[axis] = slice(start, start + length)
            return value[tuple(slices)]
        if self.operation == "slice":
            axis, start, step = self.arguments
            if not -value.ndim <= axis < value.ndim:
                raise ValueError("checkpoint slice axis is out of range")
            slices = [slice(None)] * value.ndim
            slices[axis] = slice(start, None, step)
            return value[tuple(slices)]
        if self.operation == "transpose":
            return value.transpose(self.arguments)
        if self.operation == "take":
            axis, *indices = self.arguments
            if not -value.ndim <= axis < value.ndim:
                raise ValueError("checkpoint take axis is out of range")
            if max(indices) >= value.shape[axis]:
                raise ValueError("checkpoint take index is out of range")
            return np.take(value, indices, axis=axis)
        return value.reshape(self.arguments)


@dataclass(frozen=True)
class CheckpointBinding:
    """Construct one logical parameter from explicitly named checkpoint tensors.

    Relative sources use the declaring module's checkpoint namespace. Absolute
    bindings support tied parameters without assigning a second module identity.
    """

    source: str | tuple[str, ...]
    transforms: tuple[TensorTransform, ...] = ()
    absolute: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source, (str, tuple)):
            raise TypeError("checkpoint source must be a string or tuple of strings")
        if not self.sources or any(
            not isinstance(name, str) or not name or any(not part for part in name.split(".")) for name in self.sources
        ):
            raise ValueError("checkpoint sources must be nonempty tensor paths")
        if not isinstance(self.transforms, tuple) or any(
            not isinstance(step, TensorTransform) for step in self.transforms
        ):
            raise TypeError("checkpoint transforms must be a tuple of TensorTransform declarations")
        if type(self.absolute) is not bool:
            raise TypeError("checkpoint absolute must be bool")

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.source,) if isinstance(self.source, str) else self.source

    def resolve(self, namespace: str) -> CheckpointBinding:
        if self.absolute:
            return self
        sources = tuple(f"{namespace}.{name}" if namespace else name for name in self.sources)
        return CheckpointBinding(sources[0] if isinstance(self.source, str) else sources, self.transforms, True)

    def evaluate(self, read: Callable[[str], np.ndarray]) -> np.ndarray:
        if not self.absolute:
            raise ValueError("resolve the checkpoint namespace before reading parameters")
        values = tuple(read(name) for name in self.sources)
        result = values[0] if isinstance(self.source, str) else values
        for step in self.transforms:
            result = step.apply(result)
        if isinstance(result, tuple):
            raise ValueError("a parameter binding must construct exactly one tensor")
        return np.ascontiguousarray(result)

    def to_manifest(self) -> dict:
        return {
            "sources": list(self.sources),
            "multiple": not isinstance(self.source, str),
            "absolute": self.absolute,
            "transforms": [
                {"operation": step.operation, "arguments": list(step.arguments)} for step in self.transforms
            ],
        }

    @classmethod
    def from_manifest(cls, value: dict) -> CheckpointBinding:
        sources = tuple(value["sources"])
        return cls(
            sources if value["multiple"] else sources[0],
            tuple(TensorTransform(step["operation"], tuple(step["arguments"])) for step in value["transforms"]),
            value["absolute"],
        )

    def fingerprint(self, source_fingerprint: Callable[[str], str]) -> str:
        payload = self.to_manifest(), tuple(source_fingerprint(name) for name in self.sources)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class OperandBinding:
    """Backend-owned association from a local operand to one logical parameter."""

    slot: str
    parameter: str
    spec: tir.TensorSpec
    parameter_spec: tir.TensorSpec
    checkpoint: CheckpointBinding
    representation: str = "identity"
    part: str = "value"
    bits: int = 16

    def __post_init__(self) -> None:
        if not self.slot or not self.parameter or not self.checkpoint.absolute:
            raise ValueError("operand bindings require local slots, logical identities and resolved checkpoint plans")
        if self.representation == "identity":
            if self.spec != self.parameter_spec or self.part != "value" or self.bits != 16:
                raise ValueError("identity operands must preserve the logical parameter specification")
        elif self.representation not in ("ssfp_linear", "ssfp_experts", "ssfp_conv2d"):
            raise ValueError("unsupported backend operand representation")
        elif type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8) or self.part not in ("mantissa", "scale"):
            raise ValueError("SSFP operands require 4–8 bits and an explicit mantissa/scale part")

    def fingerprint(self, source_fingerprint: Callable[[str], str]) -> str:
        value = self.to_manifest()
        value.pop("slot")
        value.pop("parameter")
        value["checkpoint_content"] = self.checkpoint.fingerprint(source_fingerprint)
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def to_manifest(self) -> dict:
        return {
            "slot": self.slot,
            "parameter": self.parameter,
            "shape": list(self.spec.shape),
            "dtype": self.spec.dtype,
            "parameter_shape": list(self.parameter_spec.shape),
            "parameter_dtype": self.parameter_spec.dtype,
            "checkpoint_binding": self.checkpoint.to_manifest(),
            "representation": self.representation,
            "part": self.part,
            "bits": self.bits,
        }

    def recipe(self) -> tir.WeightRecipe:
        return tir.WeightRecipe(
            self.parameter,
            self.parameter_spec,
            self.representation,
            (
                ("part", self.part),
                ("bits", self.bits),
                ("operand_binding", json.dumps(self.to_manifest(), sort_keys=True)),
            ),
        )

    @classmethod
    def from_recipe(cls, recipe: tir.WeightRecipe) -> OperandBinding:
        value = json.loads(dict(recipe.attributes)["operand_binding"])
        return cls(
            value["slot"],
            value["parameter"],
            tir.TensorSpec(tuple(value["shape"]), value["dtype"]),
            tir.TensorSpec(tuple(value["parameter_shape"]), value["parameter_dtype"]),
            CheckpointBinding.from_manifest(value["checkpoint_binding"]),
            value["representation"],
            value["part"],
            value["bits"],
        )
