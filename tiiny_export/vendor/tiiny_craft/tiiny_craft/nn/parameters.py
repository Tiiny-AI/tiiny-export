"""Logical parameter slots and scoped binding to SDK-owned constant values."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import Field, dataclass, field, fields, make_dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, cast

import tiiny_ir as tir
from mlir_hmcc import ir

from ..ir.debug import name_parameter
from ..parameter_binding import CheckpointBinding, OperandBinding


if TYPE_CHECKING:
    from .module import Module


class ParameterBundle(Protocol):
    """An SDK-compatible flat dataclass of ConstantBinding or captured ir.Value fields."""

    __dataclass_fields__: ClassVar[dict[str, Field[object]]]


@dataclass(frozen=True, eq=False)
class OperandLayout:
    """Backend operand specifications for a logical parameter, independent of its checkpoint plan."""

    name: str
    attributes: tuple[tuple[str, str | int], ...]
    outputs: tuple[tuple[str, tir.TensorSpec], ...]

    def __post_init__(self) -> None:
        if not self.name or not self.outputs or len(dict(self.outputs)) != len(self.outputs):
            raise ValueError("parameter transforms require uniquely named output specifications")
        if len(dict(self.attributes)) != len(self.attributes) or "part" in dict(self.attributes):
            raise ValueError("parameter transform attributes must be unique; part is reserved")


@dataclass(frozen=True, eq=False)
class Parameter:
    """Identity-based typed logical parameter; stores neither payload nor MLIR values."""

    shape: tuple[int, ...]
    dtype: str = "float16"
    source: str | None = None
    binding: CheckpointBinding | None = None

    def __post_init__(self) -> None:
        spec = self.spec
        object.__setattr__(self, "shape", spec.shape)
        object.__setattr__(self, "dtype", spec.dtype)
        if self.source is not None and (not isinstance(self.source, str) or not self.source):
            raise ValueError("parameter source must be a nonempty checkpoint key")
        if self.binding is not None and (not isinstance(self.binding, CheckpointBinding) or self.source is not None):
            raise ValueError("declare one CheckpointBinding instead of combining binding and legacy source")

    @property
    def spec(self) -> tir.TensorSpec:
        return tir.TensorSpec(self.shape, self.dtype)

    def value(self) -> ir.Value | tuple[ir.Value, ir.Value]:
        values = _active_bindings.get()
        if values is None or self not in values:
            raise RuntimeError("parameter is unbound; enter parameter_schema.bind(constants) inside the block")
        value = values[self]
        if tir.is_executing():
            return value
        if isinstance(value, tuple):
            if any(part.type.context != ir.Context.current for part in value):
                raise ValueError("parameter binding belongs to another MLIR Context")
            return value
        if value.type.context != ir.Context.current:
            raise ValueError("parameter binding belongs to another MLIR Context")
        return value


_active_bindings: ContextVar[dict[Parameter, ir.Value] | None] = ContextVar("tiiny_craft_parameters", default=None)


@dataclass(frozen=True)
class NamedParameter:
    name: str
    parameter: Parameter


@dataclass(frozen=True)
class ParameterQuantization:
    """Declare the native checkpoint tensor behind an SSFP operand pair."""

    mantissa: Parameter
    scale: Parameter
    source_shape: tuple[int, ...]
    bits: Literal[4, 5, 6, 7, 8]
    kind: Literal["linear", "conv2d"] = "linear"
    kernel_size: tuple[int, int] | None = None
    groups: int = 1

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8):
            raise ValueError("parameter quantization requires 4 through 8 bits")
        rank = {"linear": 2, "conv2d": 4}.get(self.kind)
        if (
            rank is None
            or len(self.source_shape) != rank
            or any(type(size) is not int or size < 1 for size in self.source_shape)
        ):
            raise ValueError("invalid native quantized weight shape or kind")
        if type(self.groups) is not int or self.groups < 1:
            raise ValueError("quantized groups must be a positive integer")
        if self.kind == "conv2d" and self.kernel_size != self.source_shape[-2:]:
            raise ValueError("convolution kernel must match the native weight shape")
        if self.kind == "linear" and (self.kernel_size is not None or self.groups != 1):
            raise ValueError("linear quantization does not accept convolution metadata")
        outputs, inputs = self.source_shape[:2]
        blocks = (inputs + 63) // 64
        if self.kind == "conv2d":
            blocks *= self.source_shape[2] * self.source_shape[3]
        if self.mantissa.spec != tir.TensorSpec((blocks, 64, outputs), "int8") or self.scale.spec != tir.TensorSpec(
            (blocks, 1, outputs)
        ):
            raise ValueError("quantized operand specifications do not match the native weight")


@dataclass(frozen=True)
class WeightName:
    """Override a module parameter's checkpoint path relative to the layer prefix."""

    parameter: str
    checkpoint: str


@dataclass(frozen=True)
class ParameterSchema:
    """Snapshot of module paths; the SDK owns layer capture, transforms and scheduling."""

    _module: Module = field(repr=False)
    parameters: tuple[NamedParameter, ...]
    _bundle_type: type = field(init=False, repr=False)
    slots: tuple[NamedParameter, ...] = field(init=False)
    _expansions: tuple[tuple[Parameter, tuple[Parameter, ...]], ...] = field(init=False, repr=False)
    _layouts: tuple[tuple[Parameter, OperandLayout], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.parameters:
            raise ValueError("parameter_schema requires at least one parameter")
        slots = []
        expansions = []
        layouts = self._module.parameter_layouts()
        object.__setattr__(self, "_layouts", tuple(layouts.items()))
        for item in self.parameters:
            parameter = item.parameter
            layout = layouts.get(parameter)
            if layout is None:
                slots.append(item)
                continue
            prefix = item.name.rpartition(".")[0]
            parts = tuple(Parameter(spec.shape, spec.dtype) for _, spec in layout.outputs)
            slots.extend(
                NamedParameter(f"{prefix}.{name}" if prefix else name, part)
                for (name, _), part in zip(layout.outputs, parts, strict=True)
            )
            expansions.append((parameter, parts))
        object.__setattr__(self, "slots", tuple(slots))
        object.__setattr__(self, "_expansions", tuple(expansions))
        bundle_type = make_dataclass(
            "LayerParameters",
            [(f"p{i}", tir.ConstantBinding | ir.Value) for i in range(len(self.slots))],
            frozen=True,
        )
        object.__setattr__(self, "_bundle_type", bundle_type)

    def _validate_structure(self) -> None:
        if self._module.named_parameters() != self.parameters:
            raise ValueError("module parameters changed after schema creation; obtain a new parameter_schema")
        if self._module.parameter_layouts() != dict(self._layouts):
            raise ValueError("backend operand layouts changed after schema creation")

    def bindings(
        self,
        *,
        prefix: str = "",
        names: tuple[WeightName, ...] = (),
        logical_prefix: str | None = None,
        checkpoint_prefix: str | None = None,
    ) -> ParameterBundle:
        """Declare checkpoint paths without reading weights; reuse this schema across layers/buckets."""
        self._validate_structure()
        if not isinstance(prefix, str) or (prefix and any(not part for part in prefix.split("."))):
            raise ValueError("prefix must be empty or a dot-separated path without empty components")
        logical_prefix = prefix if logical_prefix is None else logical_prefix
        checkpoint_prefix = prefix if checkpoint_prefix is None else checkpoint_prefix
        paths = self.checkpoint_paths(names)
        checkpoints = self._module.checkpoint_bindings(namespace=checkpoint_prefix)
        for item, path in zip(self.parameters, paths, strict=True):
            if path != item.name:
                checkpoints[item.name] = CheckpointBinding(path).resolve(checkpoint_prefix)
        bindings = []
        slot_index = 0
        layouts = dict(self._layouts)
        for item in self.parameters:
            parameter = item.parameter
            layout = layouts.get(parameter)
            logical = f"{logical_prefix}.{item.name}" if logical_prefix else item.name
            if layout is None:
                outputs = (("value", parameter.spec),)
            else:
                outputs = layout.outputs
            for part, spec in outputs:
                slot = self.slots[slot_index].name
                slot_index += 1
                recipe = None
                if parameter.dtype != "int8":
                    representation = layout.name if layout is not None else "identity"
                    bits = dict(layout.attributes)["bits"] if layout is not None else 16
                    operand = OperandBinding(
                        slot, logical, spec, parameter.spec, checkpoints[item.name], representation, part, bits
                    )
                    recipe = operand.recipe()
                key = f"{logical_prefix}.{slot}" if logical_prefix else slot
                bindings.append(tir.ConstantBinding(key, spec, recipe))
        return cast(ParameterBundle, self._bundle_type(*bindings))

    def checkpoint_paths(self, names: tuple[WeightName, ...]) -> tuple[str, ...]:
        overrides: dict[str, str] = {}
        known = {item.name for item in self.parameters}
        for name in names:
            if name.parameter not in known or name.parameter in overrides:
                raise ValueError(f"unknown or duplicate parameter: {name.parameter}")
            if not isinstance(name.checkpoint, str) or any(not part for part in name.checkpoint.split(".")):
                raise ValueError("checkpoint must be a nonempty dot-separated path")
            overrides[name.parameter] = name.checkpoint
        paths = tuple(overrides.get(item.name, item.name) for item in self.parameters)
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate checkpoint paths; tied weights require explicit binding")
        return paths

    def combine(self, **components: ParameterBundle) -> ParameterBundle:
        """Bind an outlined block to independently named logical component parameters."""
        slots = {item.name: index for index, item in enumerate(self.slots)}
        values = {}
        for name, bundle in components.items():
            child = getattr(self._module, name, None)
            if child is None or not callable(getattr(child, "parameter_schema", None)):
                raise ValueError(f"{name}: unknown component in parameter composition")
            schema = child.parameter_schema()
            if type(bundle) is not schema._bundle_type:
                raise TypeError("component bindings must come from that component's parameter schema")
            for item, item_field in zip(schema.slots, fields(bundle), strict=True):
                local = f"{name}.{item.name}"
                if local not in slots:
                    raise ValueError(f"{local}: component operand is absent from the outlined block")
                binding = getattr(bundle, item_field.name)
                operand = OperandBinding.from_recipe(binding.recipe)
                values[slots[local]] = replace(binding, recipe=replace(operand, slot=local).recipe())
        if set(values) != set(range(len(self.slots))):
            raise ValueError("component composition must bind every outlined-block operand")
        return cast(ParameterBundle, self._bundle_type(*(values[index] for index in range(len(self.slots)))))

    @contextmanager
    def bind(self, constants: ParameterBundle) -> Iterator[None]:
        """Resolve parameter slots only while tracing this block; restore outer bindings on exit."""
        self._validate_structure()
        if type(constants) is not self._bundle_type:
            raise TypeError("constants must come from this parameter schema through the SDK")
        values = dict(_active_bindings.get() or {})
        resolver = tir.current_resolver()
        for index, item in enumerate(self.slots):
            value = getattr(constants, f"p{index}")
            if resolver is not None:
                binding = getattr(value, "binding", value)
                if isinstance(binding, tir.ConstantBinding):
                    if binding.spec != item.parameter.spec:
                        raise ValueError(f"invalid deferred binding for parameter {item.name}")
                    values[item.parameter] = resolver(value) if binding is value else value
                    continue
                if tuple(getattr(value, "shape", ())) != item.parameter.spec.shape:
                    raise ValueError(f"invalid deferred binding for parameter {item.name}")
                values[item.parameter] = value
                continue
            if not isinstance(value, ir.Value):
                raise TypeError("bind expects SDK-captured IR values, not checkpoint declarations")
            if value.type.context != ir.Context.current or value.type != item.parameter.spec.ir_type():
                raise ValueError(f"invalid context, shape or dtype for parameter {item.name}")
            name_parameter(value, item.name)
            values[item.parameter] = value
        for parameter, parts in self._expansions:
            values[parameter] = tuple(values[part] for part in parts)
        token = _active_bindings.set(values)
        try:
            yield
        finally:
            _active_bindings.reset(token)
