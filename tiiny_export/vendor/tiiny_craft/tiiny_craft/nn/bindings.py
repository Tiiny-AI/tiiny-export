"""Collect explicit parameter bindings and adapt them to native SDK stages."""

from collections.abc import Iterable, Sequence
from copy import copy
from dataclasses import fields, replace
from typing import Any

import tiiny_ir as tir

from ..metadata import construction_key
from ..parameter_binding import CheckpointBinding, OperandBinding
from ..weights.registry import BindingRegistry
from .module import Module
from .parameters import ParameterBundle, ParameterQuantization


class ModelBindings:
    """Associate checkpoint plans, logical parameters and independently named operands."""

    def __init__(self) -> None:
        self.registry = BindingRegistry()
        self._specs: dict[str, tir.TensorSpec] = {}
        self._finished = False
        self._constant_rules: dict[str, tuple] = {}

    def bind_model(
        self,
        model: Module,
        *,
        prefix: str = "",
        logical_prefix: str | None = None,
        indices: Iterable[int] | None = None,
        layer_ports: Any = None,
        shared_ports: Any = None,
    ) -> tir.Stage:
        if not isinstance(model, Module) or not model.named_parameters():
            raise ValueError("bind_model requires a parameter-owning Module; use as_block for parameterless models")
        return self.bind_component(
            model,
            prefix=prefix,
            logical_prefix=logical_prefix,
            indices=indices,
            layer_ports=layer_ports,
            shared_ports=shared_ports,
        )

    def bind_component(
        self,
        model: Module,
        *,
        prefix: str = "",
        logical_prefix: str | None = None,
        indices: Iterable[int] | None = None,
        layer_ports: Any = None,
        shared_ports: Any = None,
        parameter_rows: Sequence[ParameterBundle] | None = None,
    ) -> tir.Stage:
        candidate = copy(self)
        candidate.registry = copy(self.registry)
        candidate.registry._entries = list(self.registry._entries)
        candidate.registry.parameter_bindings = dict(self.registry.parameter_bindings)
        candidate.registry.operand_bindings = dict(self.registry.operand_bindings)
        candidate._specs = dict(self._specs)
        candidate._constant_rules = dict(self._constant_rules)
        stage = candidate._bind_component(
            model,
            prefix=prefix,
            logical_prefix=logical_prefix,
            indices=indices,
            layer_ports=layer_ports,
            shared_ports=shared_ports,
            parameter_rows=parameter_rows,
        )
        self.__dict__.update(candidate.__dict__)
        return stage

    def _bind_component(
        self,
        model: Module,
        *,
        prefix: str,
        logical_prefix: str | None,
        indices: Iterable[int] | None,
        layer_ports: Any,
        shared_ports: Any,
        parameter_rows: Sequence[ParameterBundle] | None,
    ) -> tir.Stage:
        if self._finished:
            raise RuntimeError("model bindings are already finalized")
        if not isinstance(model, Module):
            raise TypeError("bind_component requires a craft Module")
        logical_prefix = prefix if logical_prefix is None else logical_prefix
        constants = []
        for _, constant in model.named_constants():
            rule = constant.shape, constant.dtype, construction_key(constant.builder)
            previous = self._constant_rules.get(constant.name)
            if previous is not None and previous != rule:
                raise ValueError(f"{constant.name}: conflicting module constant recipes")
            if previous is None:
                constants.append(constant)
            self._constant_rules[constant.name] = rule
        schema = model.parameter_schema() if model.named_parameters() else None
        if schema is None and indices is not None:
            raise ValueError("parameterless components do not have checkpoint row indices")
        if indices is not None and parameter_rows is not None:
            raise ValueError("provide indices or explicit parameter rows")
        namespaces = tuple(indices) if indices is not None else (None,)
        if indices is not None and (
            not namespaces
            or any(type(i) is not int or i < 0 for i in namespaces)
            or len(set(namespaces)) != len(namespaces)
        ):
            raise ValueError("indices must be distinct nonnegative integers")
        definitions = tuple(parameter_rows) if parameter_rows is not None else namespaces
        rows = []
        for definition in definitions if schema is not None else ():
            index = definition if parameter_rows is None else None
            checkpoint_namespace = f"{prefix}.{index}" if index is not None else prefix
            logical_namespace = f"{logical_prefix}.{index}" if index is not None else logical_prefix
            row = (
                definition
                if parameter_rows is not None
                else model.weights(logical_prefix=logical_namespace, checkpoint_prefix=checkpoint_namespace)
            )
            # Compatibility with explicitly prequantized modules: the module owns
            # its group declaration, so source/operand associations stay explicit.
            replacements = {}
            by_parameter = {
                slot.parameter: (field.name, slot, getattr(row, field.name))
                for slot, field in zip(schema.slots, fields(row), strict=True)
            }

            def groups(module: Module, owner: str) -> None:
                for group in module.quantized_parameters():
                    if not isinstance(group, ParameterQuantization):
                        raise TypeError("quantized_parameters must return ParameterQuantization declarations")
                    logical = ".".join(part for part in (logical_namespace, owner, "weight") if part)
                    source = ".".join(part for part in (checkpoint_namespace, owner, "weight") if part)
                    checkpoint = CheckpointBinding(source, absolute=True)
                    representation = {"linear": "ssfp_linear", "conv2d": "ssfp_conv2d"}[group.kind]
                    for part, parameter in (("mantissa", group.mantissa), ("scale", group.scale)):
                        if parameter not in by_parameter:
                            raise ValueError("quantized groups must reference declared parameters")
                        field, slot, binding = by_parameter[parameter]
                        paths = schema.checkpoint_paths(getattr(model, "_weight_names", ()))
                        declared_path = paths[[item.parameter for item in schema.parameters].index(parameter)]
                        if declared_path != slot.name:
                            raise ValueError("physical operands cannot override a declared pair's checkpoint source")
                        if field in replacements:
                            raise ValueError("quantized groups must reference distinct parameters")
                        operand = OperandBinding(
                            slot.name,
                            logical,
                            binding.spec,
                            tir.TensorSpec(group.source_shape),
                            checkpoint,
                            representation,
                            part,
                            group.bits,
                        )
                        replacements[field] = replace(binding, recipe=operand.recipe())
                for name, child in vars(module).items():
                    if not name.startswith("_") and isinstance(child, Module):
                        groups(child, f"{owner}.{name}" if owner else name)

            groups(model, "")
            if replacements:
                row = replace(row, **replacements)
            operands = {}
            for field in fields(row):
                binding = getattr(row, field.name)
                if binding.recipe is None:
                    raise ValueError(f"{binding.key}: parameter has no explicit OperandBinding")
                operand = OperandBinding.from_recipe(binding.recipe)
                operands.setdefault(operand.parameter, {})[binding.key] = operand
                previous = self._specs.get(binding.key)
                if previous is not None and previous != binding.spec:
                    raise ValueError(f"{binding.key}: conflicting operand specifications")
                self._specs[binding.key] = binding.spec
            for group in operands.values():
                self.registry.register_bound_parameter(group)
            rows.append(row)
        for constant in constants:
            self.registry.register_constant(
                constant.name, shape=constant.shape, dtype=constant.dtype, builder=constant.builder
            )
        return tir.stage(
            model.as_block(),
            steps=1,
            capacity=len(rows) or 1,
            constants=tuple(rows) or None,
            layer_ports=layer_ports,
            shared_ports=shared_ports,
        )

    def finish(self) -> BindingRegistry:
        if self._finished:
            raise RuntimeError("model bindings are already finalized")
        registry = self.registry.bind(self._specs)
        self._finished = True
        return registry
