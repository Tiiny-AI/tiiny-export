"""Lower recorded @program graphs to sequential or dataflow tiiny_ir Programs."""

from __future__ import annotations

from typing import Any

import tiiny_ir as tir

from ._program_coalesce import _coalesce_dataflow_body, _CoalescedLoop
from ._program_ir import (
    _merge_stages,
    _RecordedAssemble,
    _RecordedCall,
    _RecordedPartition,
    _StageInputs,
)


def _identity(hidden: Any) -> Any:
    return hidden


def _is_sequential_chain(
    data_ports: tuple[tuple[str, tir.TensorSpec], ...],
    calls: list[_RecordedCall],
    return_names: tuple[str, ...],
    result_names: tuple[str, ...],
    partitions: list[_RecordedPartition],
    assemblies: list[_RecordedAssemble],
    port_names: tir.PortNaming | None,
) -> bool:
    if partitions or assemblies or port_names is not None:
        return False
    if len(data_ports) != 1 or data_ports[0][1].dtype != "float16":
        return False
    if result_names or len(return_names) != 1 or not calls:
        return False
    expected = data_ports[0][0]
    for call in calls:
        if call.input_names != (expected,) or len(call.output_names) != 1:
            return False
        expected = call.output_names[0]
    return return_names[0] == expected


def _build_sequential_program(
    hidden_spec: tir.TensorSpec,
    calls: list[_RecordedCall],
) -> tuple[tir.Program, tuple[_StageInputs, ...]]:
    """Build a sequential program with a lightweight identity entry block.

    ``tiiny_ir`` attaches all stages' runtime ports and scratch to stage 0 to
    materialize the outer graph ABI; keeping stage 0 as a trivial identity
    carrier ensures real compute stages compile with only their own ports.
    """
    groups: list[list[_RecordedCall]] = []
    previous_spec: tuple[Any, ...] | None = None
    for call in calls:
        if previous_spec == call.specialization:
            groups[-1].append(call)
        else:
            groups.append([call])
        previous_spec = call.specialization
    stages: list[tir.Stage] = [tir.stage(_identity)]
    stage_inputs: list[_StageInputs] = [_StageInputs()]
    for group in groups:
        st, st_in = _merge_stages(group)
        stages.append(st)
        stage_inputs.append(st_in)
    return tir.sequence(*stages, shape=hidden_spec.shape), tuple(stage_inputs)


def _build_dataflow_program(
    data_ports: tuple[tuple[str, tir.TensorSpec], ...],
    calls: list[_RecordedCall],
    return_names: tuple[str, ...],
    result_names: tuple[str, ...],
    partitions: list[_RecordedPartition],
    assemblies: list[_RecordedAssemble],
    *,
    port_names: tir.PortNaming | None = None,
    coalesce_loops: bool = True,
) -> tuple[tir.Program, tuple[_StageInputs, ...]]:
    builder = tir.GraphBuilder(tuple(tir.NamedPort(name, spec) for name, spec in data_ports))
    env: dict[str, tir.TensorHandle] = {h.name: h for h in builder.inputs}

    for part in partitions:
        handles = builder.partition(env[part.parent], part.sizes, axis=part.axis, names=part.part_names)
        for name, handle in zip(part.part_names, handles, strict=True):
            env[name] = handle

    if coalesce_loops:
        body_ops, renames = _coalesce_dataflow_body(calls, set(env), return_names, assemblies)
    else:
        body_ops, renames = list(calls), {}

    # Stage 0 in ProgramDefinition._stages corresponds to _entry_template in tir.execute.
    stage_inputs: list[_StageInputs] = [_StageInputs()]

    def emit_call(call: _RecordedCall) -> None:
        operands = tuple(env[name] for name in call.input_names)
        out_targets = tuple(env[name] if name in env else name for name in call.output_names)
        result = builder.call(call.stage, *operands, outputs=out_targets, stage_name=call.stage_name)
        results = result if isinstance(result, tuple) else (result,)
        for name, handle in zip(call.output_names, results, strict=True):
            env[name] = handle
        stage_inputs.append(call.stage_inputs)

    for op in body_ops:
        if isinstance(op, _CoalescedLoop):
            with builder.loop(op.steps):
                for call in op.calls:
                    emit_call(call)
        else:
            emit_call(op)

    for asm in assemblies:
        part_handles = tuple(env[renames.get(name, name)] for name in asm.part_names)
        env[asm.output_name] = builder.assemble(
            part_handles,
            shape=asm.shape,
            axis=asm.axis,
            name=asm.output_name,
            part_specs=asm.part_specs,
        )

    final_return_names = tuple(renames.get(name, name) for name in return_names)
    if result_names:
        built = builder.build(
            {name: env[value] for name, value in zip(result_names, final_return_names, strict=True)},
            port_names=port_names,
        )
    elif len(final_return_names) == 1:
        built = builder.build(env[final_return_names[0]], port_names=port_names)
    else:
        built = builder.build(tuple(env[name] for name in final_return_names), port_names=port_names)
    return built, tuple(stage_inputs)
