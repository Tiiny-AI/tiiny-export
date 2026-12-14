from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_STATE_RESULT_RE = re.compile(r"^(conv_x|conv_bc|conv|state)_(\d+)$")


def craft_ports_path(hmm_path: str | Path) -> Path | None:
    path = Path(hmm_path)
    stem = path.name.removesuffix("_graph.strip.hmm").removesuffix("_graph.hmm").removesuffix(".hmm")
    candidate = path.parent / "ports" / f"{stem}.json"
    return candidate if candidate.is_file() else None


class PortMap:
    """Logical-to-physical tensor port mapping parsed from Craft ``*.ports.json``."""

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self.metadata = dict(metadata)
        graph_inputs = list(metadata.get("graph_inputs") or ())
        graph_results = list(metadata.get("graph_results") or ())
        self.physical_inputs: tuple[str, ...] = tuple(metadata.get("inputs") or ())
        self.physical_outputs: tuple[str, ...] = tuple(metadata.get("outputs") or ())
        self.cache_layouts: dict[str, dict[str, Any]] = dict(metadata.get("cache_layouts") or ())

        if not graph_inputs and self.physical_inputs and "shape" in metadata:
            # tiiny_ir Program/Stage graphs omit graph_inputs and expose one implicit input at arg0.
            self.logical_inputs: tuple[str, ...] = ("hidden",)
            self.input_specs: dict[str, dict[str, Any]] = {
                "hidden": {"shape": list(metadata["shape"]), "dtype": "float16"}
            }
        else:
            self.logical_inputs = tuple(name for name, _ in graph_inputs)
            self.input_specs = {name: dict(spec) for name, spec in graph_inputs}

        if not graph_results and self.physical_outputs:
            self.logical_outputs: tuple[str, ...] = tuple(
                "logits" if idx == 0 else f"output_{idx}" for idx in range(len(self.physical_outputs))
            )
        else:
            self.logical_outputs = tuple(graph_results)

        if len(self.physical_inputs) < len(self.logical_inputs):
            raise ValueError("ports metadata has fewer physical inputs than graph_inputs")
        if len(self.physical_outputs) < len(self.logical_outputs):
            raise ValueError("ports metadata has fewer physical outputs than graph_results")

        self.input_map: dict[str, str] = dict(zip(self.logical_inputs, self.physical_inputs))
        self.output_map: dict[str, str] = dict(zip(self.logical_outputs, self.physical_outputs))

        cache_ports: list[tuple[str, str, dict[str, Any]]] = []
        shared_input_bindings: dict[str, list[str]] = {}
        state_out_roles = {m.group(1) for out in self.logical_outputs if (m := _STATE_RESULT_RE.match(out)) is not None}
        cursor = len(self.logical_inputs)
        top_layer_ports = metadata.get("layer_ports") or ()
        top_layer_width = metadata.get("layer_width")
        top_capacity = 0 if top_layer_width == 0 or not top_layer_ports else int(metadata.get("capacity", 0) or 0)
        groups = [
            {
                "capacity": top_capacity,
                "layer_ports": top_layer_ports,
                "shared_ports": metadata.get("shared_ports") or (),
            },
            *(metadata.get("stages") or ()),
        ]
        for group in groups:
            layer_ports = list(group.get("layer_ports") or ())
            shared_ports = list(group.get("shared_ports") or ())
            capacity = int(group.get("capacity", 0) or 0)
            required = capacity * len(layer_ports) + len(shared_ports)
            if capacity < 0 or cursor + required > len(self.physical_inputs):
                raise ValueError("Missing physical ports for declared layer or shared inputs")
            for _ in range(capacity if layer_ports else 0):
                for logical_name, spec in layer_ports:
                    cache_ports.append((str(logical_name), self.physical_inputs[cursor], dict(spec)))
                    cursor += 1
            for logical_name, spec in shared_ports:
                phys_name = self.physical_inputs[cursor]
                name_str = str(logical_name)
                spec_dict = dict(spec)
                is_state_cache = (
                    phys_name in self.cache_layouts
                    or spec_dict.get("role") is not None
                    or name_str in state_out_roles
                    or name_str.removesuffix("_state") in state_out_roles
                )
                if is_state_cache:
                    cache_ports.append((name_str, phys_name, spec_dict))
                else:
                    shared_input_bindings.setdefault(name_str, []).append(phys_name)
                cursor += 1

        self.cache_ports: tuple[tuple[str, str, dict[str, Any]], ...] = tuple(cache_ports)
        self.shared_input_map: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in shared_input_bindings.items()}
        self.shared_input_names: tuple[str, ...] = tuple(shared_input_bindings.keys())
        self.positional_inputs: tuple[str, ...] = self.logical_inputs + tuple(
            n for n in self.shared_input_names if n not in self.input_map
        )
        for name, phys_tuple in self.shared_input_map.items():
            self.input_map.setdefault(name, phys_tuple[0])
        self.scratch_ports: tuple[str, ...] = tuple(self.physical_inputs[cursor:])
        self.state_output_pairs: tuple[tuple[str, str], ...] = self._pair_state_outputs()

    def _pair_state_outputs(self) -> tuple[tuple[str, str], ...]:
        """Pair logical state results (e.g. ``conv_0``, ``state_0``) with input cache ports."""
        by_role: dict[str, list[str]] = {}
        for role, phys_name, _ in self.cache_ports:
            by_role.setdefault(role, []).append(phys_name)

        role_cursors: dict[str, int] = {}
        pairs: list[tuple[str, str]] = []
        for logical_out in self.logical_outputs:
            match = _STATE_RESULT_RE.match(logical_out)
            if match is None:
                continue
            role = match.group(1)
            candidates = by_role.get(role) or by_role.get(f"{role}_state") or ()
            idx = role_cursors.get(role, 0)
            if idx < len(candidates):
                pairs.append((candidates[idx], self.output_map[logical_out]))
                role_cursors[role] = idx + 1
        return tuple(pairs)

    @classmethod
    def from_file(cls, path: str | Path) -> "PortMap":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def resolve_input(self, name: str) -> str:
        return self.input_map.get(name, name)

    def resolve_output(self, name: str) -> str:
        return self.output_map.get(name, name)

    def cache_bindings(self, other: PortMap) -> list[tuple[str, str]]:
        """Repeated roles follow layer order within each role, independent of K/V interleaving."""

        def indexed(ports):
            counts = {}
            result = {}
            for role, name, spec in ports:
                index = counts.get(role, 0)
                counts[role] = index + 1
                result[role, index] = (name, spec)
            return result

        src, dst = indexed(self.cache_ports), indexed(other.cache_ports)
        if src.keys() != dst.keys():
            raise ValueError(f"Incompatible cache roles: {src.keys() ^ dst.keys()}")
        bindings = []
        for key, (name, spec) in src.items():
            target, target_spec = dst[key]
            for field in ("role", "layer", "layer_id", "layer_index", "layout", "dtype", "shape"):
                if field in spec and field in target_spec and spec[field] != target_spec[field]:
                    raise ValueError(f"Incompatible {field} for cache {key}")
            source_layout = self.cache_layouts.get(name, {})
            target_layout = other.cache_layouts.get(target, {})
            for field in ("shape", "dtype", "strides", "format", "mem_size"):
                if field in source_layout and field in target_layout and source_layout[field] != target_layout[field]:
                    raise ValueError(f"Incompatible cache layout {field} for {key}")
            bindings.append((name, target))
        return bindings
