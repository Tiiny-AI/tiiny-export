"""Internal symbolic value, call record and stage-merging primitives for @program."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, get_args, get_origin

import tiiny_ir as tir

from ..metadata import construction_key
from .module import Module


@dataclass(frozen=True)
class _Value:
    name: str
    owner: object
    spec: tir.TensorSpec | None = None

    def __bool__(self) -> bool:
        raise TypeError("@program cannot branch on tensor values; put tensor computation inside @component")

    def __eq__(self, other: object) -> bool:
        raise TypeError("@program cannot compare tensor values; put tensor computation inside @component")

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__


@dataclass(frozen=True)
class _PortRef:
    spec: Any
    path: tuple[str | int, ...]
    layered: bool

    def __bool__(self) -> bool:
        raise TypeError("@program cannot branch on runtime state")


@dataclass(frozen=True)
class _StageInputs:
    layers: tuple[tuple[str | int, ...], ...] = ()
    shared: tuple[str | int, ...] | None = None


@dataclass(frozen=True)
class _RecordedCall:
    stage: tir.Stage
    stage_inputs: _StageInputs
    specialization: tuple[Any, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    stage_name: str | None = None


@dataclass(frozen=True)
class _RecordedPartition:
    parent: str
    sizes: tuple[int, ...]
    axis: int
    part_names: tuple[str, ...]


@dataclass(frozen=True)
class _RecordedAssemble:
    part_names: tuple[str, ...]
    shape: tuple[int, ...]
    axis: int
    output_name: str
    part_specs: tuple[tir.TensorSpec, ...] | None


def _validate_namespace(name: str | None, *, label: str) -> None:
    if name is not None and (not isinstance(name, str) or (name and any(not part for part in name.split(".")))):
        raise ValueError(f"{label} must be empty or a dot-separated path")


def _result_count(forward: Callable[..., Any]) -> int:
    annotation = inspect.signature(forward).return_annotation
    if annotation is inspect.Signature.empty or annotation in (None, type(None)):
        raise TypeError("@component requires a tensor or fixed tuple of tensors return annotation")
    if isinstance(annotation, str):
        expression = ast.parse(annotation, mode="eval").body
        if isinstance(expression, ast.Constant) and expression.value is None:
            raise TypeError("@component requires tensor results")
        if isinstance(expression, ast.Subscript):
            base = expression.value
            name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
            if name in ("tuple", "Tuple"):
                elements = expression.slice.elts if isinstance(expression.slice, ast.Tuple) else (expression.slice,)
                if not elements or any(isinstance(item, ast.Constant) and item.value is Ellipsis for item in elements):
                    raise TypeError("@component requires a fixed tuple of tensor results")
                return len(elements)
        return 1
    if get_origin(annotation) is tuple:
        arguments = get_args(annotation)
        if not arguments or Ellipsis in arguments:
            raise TypeError("@component requires a fixed tuple of tensor results")
        return len(arguments)
    return 1


def _specialization(module: Module) -> tuple[Any, ...]:
    # Unknown configuration objects keep their identity: conservative misses
    # are preferable to reusing a forward with different Python behavior.
    def key(value: object) -> Any:
        if isinstance(value, Module):
            return (
                type(value),
                type(value).forward if hasattr(type(value), "forward") else None,
                tuple((name, key(item)) for name, item in vars(value).items() if name != "_parameter_schema"),
            )
        return construction_key(value)

    return key(module)


def _merge_stages(calls: Sequence[_RecordedCall]) -> tuple[tir.Stage, _StageInputs]:
    first = calls[0]
    if len(calls) == 1:
        return first.stage, first.stage_inputs
    constants = first.stage.constants
    if constants is not None:
        rows = tuple(row for item in calls for row in item.stage.constants.rows)  # type: ignore[union-attr]
        constants = replace(constants, rows=rows)
    steps = len(calls)
    merged_stage = replace(
        first.stage,
        steps=steps,
        capacity=steps,
        constants=constants,
    )
    merged_inputs = _StageInputs(
        layers=tuple(path for item in calls for path in item.stage_inputs.layers),
        shared=first.stage_inputs.shared,
    )
    return merged_stage, merged_inputs
