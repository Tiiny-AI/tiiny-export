"""Record component calls in an ordinary static forward as a native SDK program."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from functools import wraps
from typing import Any

import tiiny_ir as tir

from ..metadata import construction_key
from ..weights.registry import BindingRegistry
from ._program_coalesce import _coalesce_dataflow_body, _CoalescedLoop, _try_fold_loop
from ._program_ir import (
    _merge_stages,
    _PortRef,
    _RecordedAssemble,
    _RecordedCall,
    _RecordedPartition,
    _result_count,
    _specialization,
    _StageInputs,
    _validate_namespace,
    _Value,
)
from ._program_lowering import _build_dataflow_program, _build_sequential_program, _is_sequential_chain
from .bindings import ModelBindings
from .containers import ModuleList
from .module import Module


_recording: ContextVar[_Recorder | None] = ContextVar("craft_program_recording", default=None)

__all__ = [
    "ProgramDefinition",
    "assemble",
    "component",
    "define",
    "partition",
    "program",
    "_CoalescedLoop",
    "_coalesce_dataflow_body",
    "_merge_stages",
    "_try_fold_loop",
]


def component(
    forward: Callable[..., Any] | None = None,
    *,
    checkpoint: str | None = None,
    logical: str | None = None,
) -> Callable[..., Any]:
    """Mark an independent compute boundary; nested ordinary modules are inlined.

    ``checkpoint`` overrides this component's absolute checkpoint namespace;
    ``logical`` overrides its logical parameter namespace.
    Runtime arguments after leading tensor values are one layer bundle, one
    shared bundle, or both in that order. Their roles come from @program inputs,
    not their names.
    """
    _validate_namespace(checkpoint, label="checkpoint")
    _validate_namespace(logical, label="logical")

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def call(module: Module, *args: Any, **kwargs: Any) -> Any:
            recorder = _recording.get()
            if recorder is not None:
                return recorder.call(module, checkpoint, logical, args, kwargs)
            return function(module, *args, **kwargs)

        call.__craft_component__ = True
        return call

    return decorate(forward) if forward is not None else decorate


def program(forward: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a static orchestration forward containing component calls and loops."""

    @wraps(forward)
    def call(module: Module, *args: Any, **kwargs: Any) -> Any:
        recorder = _recording.get()
        if recorder is None:
            raise RuntimeError("use craft.define(model, specs...) or Session.run(model, tensors...)")
        if recorder.model is not module:
            raise ValueError("nested @program boundaries are unsupported; use ordinary helper modules")
        return forward(module, *args, **kwargs)

    call.__craft_program__ = True
    return call


def partition(
    tensor: Any,
    sizes: Sequence[int],
    *,
    axis: int = 1,
    names: Sequence[str] | None = None,
) -> tuple[Any, ...]:
    """Split a declared @program FP16 input into contiguous zero-copy device views."""
    recorder = _recording.get()
    if recorder is None:
        raise RuntimeError("craft.partition may only be called inside @craft.program")
    return recorder.partition(tensor, tuple(sizes), axis=axis, names=names)


def assemble(
    parts: Sequence[Any],
    *,
    shape: Sequence[int],
    axis: int = 1,
    name: str | None = None,
    part_specs: Sequence[tir.TensorSpec] | None = None,
) -> Any:
    """Assemble computed @component outputs into one contiguous zero-copy graph output."""
    recorder = _recording.get()
    if recorder is None:
        raise RuntimeError("craft.assemble may only be called inside @craft.program")
    return recorder.assemble(
        tuple(parts),
        shape=tuple(shape),
        axis=axis,
        name=name,
        part_specs=tuple(part_specs) if part_specs is not None else None,
    )


@dataclass(frozen=True)
class ProgramDefinition:
    """A compiled program declaration, its weight recipes and input/output mapping.

    Definitions contain metadata only. Keep module declarations unchanged after
    defining/capturing a program; rebuild the definition after a model change.
    """

    program: tir.Program
    weight_registry: BindingRegistry
    _signature: inspect.Signature
    _specs: Mapping[str, Any]
    _stages: tuple[_StageInputs, ...]
    _data_params: tuple[str, ...] = ()
    _result_names: tuple[str, ...] = ()

    def bind_execution_inputs(
        self, *args: Any, **kwargs: Any
    ) -> tuple[Any, tuple[Any, ...], dict[int, tir.StageInputs]]:
        supplied = self._signature.bind(*args, **kwargs).arguments

        def validate(spec: object, value: object, path: str) -> None:
            if isinstance(spec, (tuple, list)):
                if not isinstance(value, (tuple, list)) or len(value) != len(spec):
                    raise ValueError(f"{path}: runtime state count differs from the definition")
                for index, (child, tensor) in enumerate(zip(spec, value, strict=True)):
                    validate(child, tensor, f"{path}[{index}]")
            elif is_dataclass(spec) and not isinstance(spec, (tir.TensorSpec, tir.CacheSpec)):
                for field in fields(spec):
                    child = value.get(field.name) if isinstance(value, Mapping) else getattr(value, field.name, None)
                    validate(getattr(spec, field.name), child, f"{path}.{field.name}")
            elif value is None or tuple(getattr(value, "shape", ())) != spec.shape:
                raise ValueError(f"{path}: runtime shape differs from {spec.shape}")

        for name, spec in self._specs.items():
            validate(spec, supplied[name], name)

        def at(path: tuple[str | int, ...]) -> Any:
            value = supplied[path[0]]
            for index in path[1:]:
                value = value[index]
            return value

        stage_inputs = {
            index: tir.StageInputs(
                tuple(at(path) for path in stage.layers), at(stage.shared) if stage.shared is not None else None
            )
            for index, stage in enumerate(self._stages)
            if stage.layers or stage.shared is not None
        }
        data_params = self._data_params or (next(iter(self._signature.parameters)),)
        first = supplied[data_params[0]]
        extra_data = tuple(supplied[name] for name in data_params[1:])
        return first, extra_data, stage_inputs

    def bind_inputs(self, *args: Any, **kwargs: Any) -> tuple[Any, dict[int, tir.StageInputs]]:
        first, extra_data, stage_inputs = self.bind_execution_inputs(*args, **kwargs)
        if extra_data:
            raise ValueError("program has multiple tensor inputs; use bind_execution_inputs")
        return first, stage_inputs


class _Recorder:
    def __init__(self, model: Module, reserved_names: set[str], input_specs: Mapping[str, tir.TensorSpec]) -> None:
        self.model = model
        self.paths: dict[int, str] = {}
        self.checkpoints: dict[int, str] = {}
        self.bindings = ModelBindings()
        self.calls: list[_RecordedCall] = []
        self.partitions: list[_RecordedPartition] = []
        self.assemblies: list[_RecordedAssemble] = []
        self._input_specs = dict(input_specs)
        self._names: set[str] = set(reserved_names)
        self._counter = 0
        # Retain the existing checks for ambiguous aliases and hidden containers.
        model.named_parameters()

        def visit(module: Module, prefix: str, checkpoint_prefix: str) -> None:
            if isinstance(module, ModuleList) and module._checkpoint is not None:
                checkpoint_prefix = module._checkpoint
            self.paths[id(module)] = prefix
            self.checkpoints[id(module)] = checkpoint_prefix
            for name, child in vars(module).items():
                if not name.startswith("_") and isinstance(child, Module):
                    visit(
                        child,
                        f"{prefix}.{name}" if prefix else name,
                        f"{checkpoint_prefix}.{name}" if checkpoint_prefix else name,
                    )

        visit(model, "", "")

    def _fresh_value(self, prefix: str = "__craft_v", spec: tir.TensorSpec | None = None) -> _Value:
        while f"{prefix}_{self._counter}" in self._names:
            self._counter += 1
        name = f"{prefix}_{self._counter}"
        self._names.add(name)
        self._counter += 1
        return _Value(name, self, spec)

    def _validate_value(self, value: object) -> _Value:
        if not isinstance(value, _Value) or value.owner is not self:
            raise TypeError("@program tensor values must originate from the active @program inputs or @component calls")
        return value

    def partition(
        self,
        tensor: object,
        sizes: tuple[int, ...],
        *,
        axis: int,
        names: Sequence[str] | None,
    ) -> tuple[_Value, ...]:
        value = self._validate_value(tensor)
        parent_spec = self._input_specs.get(value.name)
        if parent_spec is None:
            raise ValueError(f"{value.name}: craft.partition requires a declared @program input tensor")
        if names is not None and len(names) != len(sizes):
            raise ValueError("partition names must match sizes length")
        shape = parent_spec.shape
        if not 0 <= axis < len(shape):
            raise ValueError(f"partition axis {axis} out of range for shape {shape}")
        parts: list[_Value] = []
        for idx, size in enumerate(sizes):
            part_spec = tir.TensorSpec((*shape[:axis], size, *shape[axis + 1 :]), parent_spec.dtype)
            if names is not None:
                part_name = names[idx]
                if not isinstance(part_name, str) or not part_name or part_name in self._names:
                    raise ValueError(f"invalid or duplicate partition name {part_name!r}")
                self._names.add(part_name)
                parts.append(_Value(part_name, self, part_spec))
            else:
                parts.append(self._fresh_value(f"{value.name}_p", part_spec))
        self.partitions.append(_RecordedPartition(value.name, sizes, axis, tuple(p.name for p in parts)))
        return tuple(parts)

    def assemble(
        self,
        parts: tuple[object, ...],
        *,
        shape: tuple[int, ...],
        axis: int,
        name: str | None,
        part_specs: tuple[tir.TensorSpec, ...] | None,
    ) -> _Value:
        checked = tuple(self._validate_value(p) for p in parts)
        if not checked:
            raise ValueError("craft.assemble requires at least one part")
        out_spec = tir.TensorSpec(shape, "float16")
        if name is not None:
            if not isinstance(name, str) or not name or name in self._names:
                raise ValueError(f"invalid or duplicate assembled output name {name!r}")
            self._names.add(name)
            out = _Value(name, self, out_spec)
        else:
            out = self._fresh_value("__craft_assembled", out_spec)
        self.assemblies.append(
            _RecordedAssemble(tuple(p.name for p in checked), shape, axis, out.name, part_specs)
        )
        return out

    def call(
        self,
        module: Module,
        checkpoint: str | None,
        logical: str | None,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> _Value | tuple[_Value, ...]:
        if id(module) not in self.paths:
            raise ValueError("@component must belong to the declared module tree")
        values = tuple(inspect.signature(module.forward).bind(*args, **kwargs).arguments.values())
        tensor_args: list[_Value] = []
        port_args: list[_PortRef] = []
        for value in values:
            if isinstance(value, _Value):
                if port_args:
                    raise TypeError("component tensor arguments must precede layer/shared state bundles")
                tensor_args.append(self._validate_value(value))
            elif isinstance(value, _PortRef):
                port_args.append(value)
            else:
                raise TypeError("component arguments must be @program tensors or declared state bundles")
        if not tensor_args:
            raise TypeError("@component requires at least one tensor argument")
        layer = shared = None
        for value in port_args:
            if value.layered and layer is None and shared is None:
                layer = value
            elif not value.layered and shared is None:
                shared = value
            else:
                raise TypeError("component state arguments must be optional layer state, optional shared state")
        layer_spec = layer.spec if layer is not None else None
        shared_spec = shared.spec if shared is not None else None
        prefix = self.checkpoints[id(module)] if checkpoint is None else checkpoint
        logical_prefix = self.paths[id(module)] if logical is None else logical
        stage = self.bindings.bind_component(
            module,
            prefix=prefix,
            logical_prefix=logical_prefix,
            layer_ports=layer_spec,
            shared_ports=shared_spec,
        )
        stage_inputs = _StageInputs(
            (layer.path,) if layer is not None else (),
            shared.path if shared is not None else None,
        )
        specialization = (
            _specialization(module),
            construction_key(layer_spec),
            construction_key(shared_spec),
            stage_inputs.shared,
        )
        count = _result_count(module.forward)
        outputs = tuple(self._fresh_value() for _ in range(count))
        self.calls.append(
            _RecordedCall(
                stage=stage,
                stage_inputs=stage_inputs,
                specialization=specialization,
                input_names=tuple(item.name for item in tensor_args),
                output_names=tuple(item.name for item in outputs),
                stage_name=self.paths[id(module)] or None,
            )
        )
        return outputs[0] if count == 1 else outputs


def define(
    model: Module,
    *args: Any,
    port_names: tir.PortNaming | None = None,
    coalesce_loops: bool = True,
    **kwargs: Any,
) -> ProgramDefinition:
    """Visit a @program forward with TensorSpecs and state bundles, without weights.

    The first input must be a TensorSpec. Remaining inputs may be additional
    TensorSpecs (multi-input DAGs), dataclass port bundles (shared state), or
    tuples/lists of bundles (per-layer state). Single-chain FP16 programs
    coalesce consecutive identical components into repeated sequence stages
    behind a lightweight identity entry carrier; general multi-input, fanout, or
    multi-output forwards build native typed dataflow schedules directly via
    ``tir.GraphBuilder`` and automatically coalesce repeating layers and
    periodic layer groups into device loops.
    """
    if _recording.get() is not None:
        raise RuntimeError("cannot define a program while recording another program")
    if not isinstance(model, Module) or not getattr(getattr(model, "forward", None), "__craft_program__", False):
        raise TypeError("define requires a craft Module with a @program forward")
    signature = inspect.signature(model.forward)
    if any(
        parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
        or parameter.default is not inspect.Parameter.empty
        for parameter in signature.parameters.values()
    ):
        raise TypeError("@program requires explicit positional inputs without defaults")
    bound = signature.bind(*args, **kwargs)
    specs = bound.arguments
    if not specs or not isinstance(next(iter(specs.values())), tir.TensorSpec):
        raise TypeError("the first @program input must be a TensorSpec")

    data_ports_list: list[tuple[str, tir.TensorSpec]] = [
        (name, spec) for name, spec in specs.items() if isinstance(spec, tir.TensorSpec)
    ]
    data_ports = tuple(data_ports_list)
    recorder = _Recorder(model, {name for name, _ in data_ports}, dict(data_ports))

    def ports(value: object, path: tuple[str | int, ...], layered: bool = False) -> _PortRef | tuple[Any, ...]:
        if isinstance(value, (tuple, list)) and not layered:
            return tuple(ports(child, (*path, index), True) for index, child in enumerate(value))
        if not is_dataclass(value) or isinstance(value, (tir.TensorSpec, tir.CacheSpec, type)):
            raise TypeError("program state requires dataclass port bundles or sequences of bundles")
        if not fields(value) or any(
            not isinstance(getattr(value, field.name), (tir.TensorSpec, tir.CacheSpec)) for field in fields(value)
        ):
            raise TypeError("port bundle fields must be TensorSpec or CacheSpec declarations")
        return _PortRef(value, path, layered)

    symbolic: dict[str, Any] = {}
    for name, spec in specs.items():
        if isinstance(spec, tir.TensorSpec):
            symbolic[name] = _Value(name, recorder, spec)
        else:
            symbolic[name] = ports(spec, (name,))

    token = _recording.set(recorder)
    try:
        result = model.forward(**symbolic)
    finally:
        _recording.reset(token)

    result_names: tuple[str, ...] = ()
    if isinstance(result, Mapping):
        result_names = tuple(result.keys())
        if any(not isinstance(name, str) or not name.isidentifier() for name in result_names):
            raise ValueError("named @program results require Python identifier names")
        raw_returns: tuple[object, ...] = tuple(result.values())
    elif isinstance(result, tuple):
        raw_returns = result
    else:
        raw_returns = (result,)

    if not recorder.calls or not raw_returns:
        raise ValueError("@program must call at least one @component and return one or more tensors")
    return_values = tuple(recorder._validate_value(item) for item in raw_returns)
    return_names = tuple(item.name for item in return_values)

    consumed = (
        {name for call in recorder.calls for name in call.input_names}
        | {name for asm in recorder.assemblies for name in asm.part_names}
        | set(return_names)
    )
    for call in recorder.calls:
        if not any(out in consumed for out in call.output_names):
            raise ValueError(
                "@program dropped an unused component call outside the sequential tensor chain or returned outputs"
            )

    if _is_sequential_chain(
        data_ports,
        recorder.calls,
        return_names,
        result_names,
        recorder.partitions,
        recorder.assemblies,
        port_names,
    ):
        built_program, stage_inputs = _build_sequential_program(data_ports[0][1], recorder.calls)
    else:
        built_program, stage_inputs = _build_dataflow_program(
            data_ports,
            recorder.calls,
            return_names,
            result_names,
            recorder.partitions,
            recorder.assemblies,
            port_names=port_names,
            coalesce_loops=coalesce_loops,
        )

    return ProgramDefinition(
        built_program,
        recorder.bindings.finish(),
        signature,
        dict(specs),
        stage_inputs,
        _data_params=tuple(name for name, _ in data_ports),
        _result_names=result_names,
    )
