"""Publish semantic MLIR views separately from SDK compilation and cache artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from math import prod
from pathlib import Path
from typing import Any

from tiiny_export.core.io import write_json


def _snake_name(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def emit_program_artifacts(
    program: Any,
    directory: str | Path,
    *,
    block_names: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Lower a debug copy without weights or compilation; publish its index last.

    Full files retain all attributes and constants and can be parsed again. Readable
    files elide large payloads and are explicitly diagnostic, not compiler inputs.
    """
    import tiiny_ir as tir
    from mlir_hmcc import ir
    from mlir_hmcc.dialects import hmint, hmir, xh2

    from tiiny_craft.ir.debug import readable_ir

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    with readable_ir():
        lowered = tir.lower_program(program)
    names = {} if block_names is None else block_names
    blocks: list[dict[str, Any]] = []
    invocations: list[dict[str, Any]] = []
    published: dict[tuple[str, str], dict[str, Any]] = {}
    used_names: set[str] = set()
    for block in lowered.blocks:
        with ir.Context() as context, ir.Location.unknown():
            hmir.register_dialect(context)
            hmint.register_dialect(context)
            xh2.register_dialect(context)
            module = ir.Module.parse(block.bytecode)
            (entry,) = module.body.operations
            source_name = entry.location.name_str if entry.location.is_a_name() else "entry"
            label = names.get(source_name, _snake_name(source_name))
            if not re.fullmatch(r"[a-z][a-z0-9_]*", label):
                raise ValueError(f"invalid debug block name: {label!r}")
            module.operation.verify()
            full_text = module.operation.get_asm(use_name_loc_as_prefix=True, enable_debug_info=True) + "\n"
            digest = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            identity = (label, digest)
            if identity not in published:
                stem = label if label not in used_names else f"{label}_{digest[:12]}"
                used_names.add(stem)
                full_path = target / f"{stem}.mlir"
                view_path = target / f"{stem}.readable.mlir"
                full_path.write_text(full_text, encoding="utf-8")
                view = module.operation.get_asm(use_name_loc_as_prefix=True, large_elements_limit=16)
                view_path.write_text(
                    "// Diagnostic view: large constants may be elided. Use the sibling .mlir for parsing.\n"
                    f"// Module: {source_name}\n{view}\n",
                    encoding="utf-8",
                )
                artifact = {
                    "name": stem,
                    "module": source_name,
                    "mlir": full_path.name,
                    "readable": view_path.name,
                    "sha256": digest,
                }
                blocks.append(artifact)
                published[identity] = artifact
        invocations.append(
            {
                "adapter": block.adapter,
                "block": published[identity]["name"],
                "inputs": list(block.input_types),
                "outputs": list(block.output_types),
                "constants": [
                    {
                        "slot": constant.name,
                        "shape": list(constant.spec.shape),
                        "dtype": constant.spec.dtype,
                        "checkpoints": list(constant.checkpoint_keys),
                        "bindings": [
                            _binding_manifest(key, recipe)
                            for key, recipe in zip(constant.checkpoint_keys, constant.recipes, strict=True)
                        ]
                        if constant.recipes
                        else [],
                    }
                    for constant in block.constants
                ],
            }
        )

    calls = []
    adapters = {invocation["adapter"]: invocation["block"] for invocation in invocations}

    def visit(statements, loops=()):
        for statement in statements:
            if hasattr(statement, "calls"):
                yield from visit(statement.calls, (*loops, statement))
            else:
                yield statement, loops

    dataflow_meta: dict[str, Any] | None = None
    if lowered.dataflow is not None:
        flow = lowered.dataflow
        for call, loops in visit(flow.body):
            calls.append(
                {
                    "adapter": f"sdk_invoke_{call.stage}",
                    "block": adapters[f"sdk_invoke_{call.stage}"],
                    "inputs": list(call.inputs),
                    "outputs": list(call.outputs),
                    "iterations": prod(loop.steps for loop in loops),
                    "loops": [
                        {"capacity": loop.steps, "length": loop.length, "tile": loop.tile, "index": loop.index}
                        for loop in loops
                    ],
                }
            )
        dataflow_meta = {
            "arguments": [
                {"name": port.name, "shape": list(port.spec.shape), "dtype": port.spec.dtype} for port in flow.arguments
            ],
            "results": list(flow.results),
            "buffers": [
                {"name": buf.name, "shape": list(buf.spec.shape), "dtype": buf.spec.dtype} for buf in flow.buffers
            ],
            "readonly": [
                {"name": port.name, "shape": list(port.spec.shape), "dtype": port.spec.dtype}
                for port, _ in flow.readonly
            ],
            "views": [
                {
                    "name": view.tensor.name,
                    "source": view.source.name,
                    "shape": list(view.tensor.spec.shape),
                    "dtype": view.tensor.spec.dtype,
                    "offset": view.offset,
                    "index": view.index,
                    "step": view.step,
                    "count": view.count,
                    "axis": view.axis,
                    "axis_origin": view.axis_origin,
                    "axis_step": view.axis_step,
                    "native": view.native,
                }
                for view in flow.views
            ],
            "input_partitions": [
                {
                    "tensor": part_grp.tensor.name,
                    "axis": part_grp.axis,
                    "shape": list(part_grp.tensor.spec.shape),
                    "dtype": part_grp.tensor.spec.dtype,
                    "parts": [
                        {"name": part.name, "shape": list(part.spec.shape), "dtype": part.spec.dtype}
                        for part in part_grp.parts
                    ],
                }
                for part_grp in flow.input_partitions
            ],
            "result_partitions": [
                {
                    "tensor": part_grp.tensor.name,
                    "axis": part_grp.axis,
                    "shape": list(part_grp.tensor.spec.shape),
                    "dtype": part_grp.tensor.spec.dtype,
                    "parts": [
                        {"name": part.name, "shape": list(part.spec.shape), "dtype": part.spec.dtype}
                        for part in part_grp.parts
                    ],
                }
                for part_grp in flow.result_partitions
            ],
        }
    schedule_header = [
        f"// {call['adapter']} [{call['block']}]: ({', '.join(call['inputs'])}) -> ({', '.join(call['outputs'])})"
        for call in calls
    ]
    schedule = "\n".join([*schedule_header, lowered.schedule_mlir])
    (target / "schedule.mlir").write_text(schedule, encoding="utf-8")
    document = {
        "version": 1,
        "purpose": "debug_only",
        "schedule": "schedule.mlir",
        "blocks": blocks,
        "invocations": invocations,
        "calls": calls,
    }
    if dataflow_meta is not None:
        document["dataflow"] = dataflow_meta
    write_json(target / "index.json", document)
    return document


def _binding_manifest(key, recipe):
    from tiiny_craft.parameter_binding import OperandBinding

    if recipe is None or "operand_binding" not in dict(recipe.attributes):
        return {"constant_key": key}
    return {"constant_key": key, **OperandBinding.from_recipe(recipe).to_manifest()}


def record_compilation(directory: str | Path, document: dict[str, Any], compiled: Any) -> None:
    """Link diagnostic names to public SDK compilation paths and cache reports."""
    target = Path(directory).resolve()
    sdk_index = target / "compiled/index.json"
    entries = json.loads(sdk_index.read_text())["entries"] if sdk_index.is_file() else []
    sdk_blocks = {entry["cache_key"]: entry for entry in entries if entry["kind"] == "blocks"}
    blocks = []
    if compiled.report is not None:
        for index, block in enumerate(compiled.report.blocks):
            record = {"name": block.name, "cache_key": block.cache_key, "cache_hit": block.cache_hit}
            if block.cache_key in sdk_blocks:
                entry = sdk_blocks[block.cache_key]
                record.update(directory=entry["directory"], artifacts=f"compiled/{entry['artifacts']}")
                blocks.append(record)
                continue
            marker = compiled.block.parent / f"{block.cache_key}.json"
            if marker.is_file():
                generation = (marker.parent / json.loads(marker.read_text())["dir"]).resolve()
                label = re.sub(r"[^a-z0-9_]+", "_", _snake_name(block.name.removesuffix(".forward"))).strip("_")
                alias = target / "compiled/blocks" / f"{index:03d}_{label}"
                alias.parent.mkdir(parents=True, exist_ok=True)
                temporary = alias.with_name(f".{alias.name}.{os.getpid()}")
                temporary.symlink_to(generation, target_is_directory=True)
                temporary.replace(alias)
                record.update(directory=str(generation), artifacts=str(alias.relative_to(target)))
            blocks.append(record)
    document["compiled"] = {
        "entry_directory": str(compiled.block.resolve()),
        **{
            name: str(path.relative_to(target) if path.is_relative_to(target) else path)
            for name, path in (("model", compiled.model.resolve()), ("kernel", compiled.kernel.resolve()))
        },
        "blocks": blocks,
    }
    write_json(Path(directory) / "index.json", document)
