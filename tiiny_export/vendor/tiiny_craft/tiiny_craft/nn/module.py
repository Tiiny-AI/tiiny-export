"""Module composition and deterministic logical parameter names."""

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields, is_dataclass
from typing import get_type_hints

import tiiny_ir as tir

from ..ir.debug import trace_forward
from ..parameter_binding import CheckpointBinding
from .parameters import NamedParameter, Parameter, ParameterBundle, ParameterQuantization, ParameterSchema, WeightName


def _contains_parameter(value: object, seen: set[int]) -> bool:
    """Reject hidden declarations, while allowing cyclic containers of plain configuration."""
    if isinstance(value, (Module, Parameter)):
        return True
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, dict):
        entries = (*value.keys(), *value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        entries = value
    elif is_dataclass(value) and not isinstance(value, type):
        entries = tuple(getattr(value, item.name) for item in fields(value))
    else:
        return False
    return any(_contains_parameter(entry, seen) for entry in entries)


class Module:
    """Compose modules using named attributes and implement an explicitly typed forward.

    No tensor loading or implicit device state is introduced. Parameter/module aliases and containers are rejected
    rather than silently assigning ambiguous checkpoint paths.
    """

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if callable(forward := cls.__dict__.get("forward")):
            cls.forward = trace_forward(forward)

    def quantized_parameters(self) -> tuple[ParameterQuantization, ...]:
        """Declare this module's quantized groups; ordinary parameters need no rule."""
        return ()

    def parameter_layouts(self) -> dict:
        """Collect backend-owned operand layouts separately from logical Parameters."""
        result = dict(getattr(self, "_parameter_layouts", {}))
        for name, value in vars(self).items():
            if not name.startswith("_") and isinstance(value, Module):
                result.update(value.parameter_layouts())
        return result

    def named_constants(self) -> tuple:
        """Collect deferred constant recipes beside the modules that consume them."""
        from ..weights.registry import DerivedConstant

        result = []
        for name, value in vars(self).items():
            if name.startswith("_"):
                continue
            if isinstance(value, DerivedConstant):
                result.append((name, value))
            elif isinstance(value, Module):
                result.extend((f"{name}.{path}", constant) for path, constant in value.named_constants())
        return tuple(result)

    def named_parameters(self) -> tuple[NamedParameter, ...]:
        result: list[NamedParameter] = []
        visited: set[int] = set()

        def visit(module: Module, prefix: str) -> None:
            if id(module) in visited:
                raise ValueError("module aliases or cycles require explicit parameter binding")
            visited.add(id(module))
            for name, value in vars(module).items():
                if name.startswith("_"):
                    continue
                path = f"{prefix}.{name}" if prefix else name
                if isinstance(value, Parameter):
                    if id(value) in visited:
                        raise ValueError(f"parameter alias at {path}; tied parameters require explicit binding")
                    visited.add(id(value))
                    result.append(NamedParameter(path, value))
                elif isinstance(value, Module):
                    visit(value, path)
                elif _contains_parameter(value, set()):
                    raise TypeError(f"{path}: put modules and parameters on named attributes, not containers")

        visit(self, "")
        return tuple(result)

    def parameter_schema(self) -> ParameterSchema:
        parameters = self.named_parameters()
        previous = getattr(self, "_parameter_schema", None)
        if previous is None or previous.parameters != parameters:
            previous = ParameterSchema(self, parameters)
            self._parameter_schema = previous
        return previous

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self.forward(*args, **kwargs)

    def set_weight_names(self, names: tuple[WeightName, ...]) -> None:
        schema = self.parameter_schema()
        schema.checkpoint_paths(names)
        self._weight_names = tuple(names)

    def set_checkpoint_bindings(self, bindings: Mapping[str, CheckpointBinding]) -> None:
        """Declare source construction relative to this module's checkpoint namespace."""
        known = {item.name for item in self.named_parameters()}
        if any(name not in known or not isinstance(binding, CheckpointBinding) for name, binding in bindings.items()):
            raise ValueError("checkpoint bindings must reference declared logical parameters")
        self._checkpoint_bindings = dict(bindings)

    def checkpoint_bindings(self, *, namespace: str = "") -> dict[str, CheckpointBinding]:
        result = {}
        for name, value in vars(self).items():
            if name.startswith("_"):
                continue
            if isinstance(value, Parameter):
                binding = value.binding or (
                    CheckpointBinding(value.source, absolute=True)
                    if value.source is not None
                    else CheckpointBinding(name)
                )
                result[name] = binding.resolve(namespace)
            elif isinstance(value, Module):
                child_namespace = f"{namespace}.{name}" if namespace else name
                result.update(
                    (f"{name}.{path}", binding)
                    for path, binding in value.checkpoint_bindings(namespace=child_namespace).items()
                )
        result.update(
            (name, binding.resolve(namespace)) for name, binding in getattr(self, "_checkpoint_bindings", {}).items()
        )
        return result

    def weights(
        self, *, prefix: str = "", logical_prefix: str | None = None, checkpoint_prefix: str | None = None
    ) -> ParameterBundle:
        """Declare one checkpoint namespace without reading tensor payloads."""
        return self.parameter_schema().bindings(
            prefix=prefix,
            names=getattr(self, "_weight_names", ()),
            logical_prefix=logical_prefix,
            checkpoint_prefix=checkpoint_prefix,
        )

    def layer_weights(
        self, *, prefix: str, indices: Iterable[int], checkpoint_prefix: str | None = None
    ) -> tuple[ParameterBundle, ...]:
        """Declare layer namespaces in execution order; all rows share one SDK bundle type."""
        if not isinstance(prefix, str) or any(not part for part in prefix.split(".")):
            raise ValueError("layer prefix must be a nonempty dot-separated path")
        layers = tuple(indices)
        if not layers or any(type(index) is not int or index < 0 for index in layers):
            raise ValueError("indices must contain nonnegative integers")
        checkpoint_prefix = prefix if checkpoint_prefix is None else checkpoint_prefix
        return tuple(
            self.weights(logical_prefix=f"{prefix}.{index}", checkpoint_prefix=f"{checkpoint_prefix}.{index}")
            for index in layers
        )

    def as_block(self) -> Callable[..., object]:
        """Preserve forward's ABI, adding captured constants only when parameters exist."""
        forward = getattr(self, "forward", None)
        if not callable(forward):
            raise TypeError("Model must implement an explicitly typed forward method")
        signature = inspect.signature(forward)
        parameters = tuple(signature.parameters.values())
        if not parameters or any(
            p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
            or p.default is not inspect.Parameter.empty
            or p.annotation is inspect.Parameter.empty
            or p.name == "constants"
            or p.name.startswith("__craft_")
            for p in parameters
        ):
            raise TypeError("forward requires typed positional parameters without defaults; constants is reserved")
        if signature.return_annotation is inspect.Signature.empty:
            raise TypeError("forward requires a return annotation")
        if not self.named_parameters():
            return tir.block(forward)
        schema = self.parameter_schema()
        arguments = ", ".join(p.name for p in parameters)
        # Only Python-validated parameter identifiers enter source. Keeping a real
        # signature lets both the SDK and Python reject invalid calls before tracing.
        source = (
            f"def compute({arguments}, constants):\n"
            "    with __craft_schema.bind(constants):\n"
            f"        return __craft_forward({arguments})\n"
        )
        namespace: dict[str, object] = {"__craft_schema": schema, "__craft_forward": forward}
        exec(compile(source, "<tiiny_craft.Model.as_block>", "exec"), namespace)
        compute = namespace["compute"]
        assert callable(compute)
        compute.__annotations__ = {**get_type_hints(forward), "constants": ParameterBundle}
        compute.__qualname__ = f"{type(self).__qualname__}.forward"
        return tir.block(compute)
