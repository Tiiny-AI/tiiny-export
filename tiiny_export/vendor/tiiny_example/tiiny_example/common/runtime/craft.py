from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .ports import PortMap
from .session import HmSession


class CraftSession(HmSession):
    """Named logical-port session backed by a Craft ``*.ports.json`` descriptor."""

    def __init__(self, model: Any, port_map: PortMap):
        super().__init__(model)
        self.port_map = port_map
        self._pending_inputs: set[str] = set()
        self._bound_inputs: set[str] = set()
        if not set(port_map.physical_inputs).issubset(self.input_names):
            raise ValueError("Craft input metadata does not match the loaded HMM")
        if not set(port_map.physical_outputs).issubset(self.output_names):
            raise ValueError("Craft output metadata does not match the loaded HMM")
        state_pairs = dict(port_map.state_output_pairs)
        for logical_in, phys_in in port_map.input_map.items():
            if phys_in not in state_pairs:
                candidates = [f"next_{logical_in}", f"new_{logical_in}"]
                if logical_in.startswith("past_"):
                    candidates.append(f"present_{logical_in.removeprefix('past_')}")
                for next_name in candidates:
                    if next_name in port_map.output_map:
                        state_pairs[phys_in] = port_map.output_map[next_name]
                        break
        self.configure_state(state_pairs)
        self._bound_inputs.update(self._state_pairs)
        state_phys_outputs = set(self._state_pairs.values())
        host_outputs = tuple(
            logical
            for logical in self.port_map.logical_outputs
            if self.port_map.resolve_output(logical) not in state_phys_outputs
        )
        self._host_outputs: tuple[str, ...] = host_outputs or self.port_map.logical_outputs
        for phys_name in self.port_map.scratch_ports:
            self.model.zero_input(phys_name)

    @property
    def logical_input_names(self) -> tuple[str, ...]:
        return self.port_map.logical_inputs

    @property
    def logical_output_names(self) -> tuple[str, ...]:
        return self.port_map.logical_outputs

    @property
    def cache_names(self) -> tuple[str, ...]:
        return tuple(phys for _, phys, _ in self.port_map.cache_ports)

    def has_input(self, name: str) -> bool:
        return name in self.port_map.input_map or super().has_input(name)

    def has_output(self, name: str) -> bool:
        return name in self.port_map.output_map or super().has_output(name)

    def input_shape(self, name: str) -> tuple[int, ...]:
        return super().input_shape(self.port_map.resolve_input(name))

    def input_dtype(self, name: str) -> torch.dtype:
        return super().input_dtype(self.port_map.resolve_input(name))

    def output_shape(self, name: str) -> tuple[int, ...]:
        return super().output_shape(self.port_map.resolve_output(name))

    def output_dtype(self, name: str) -> torch.dtype:
        return super().output_dtype(self.port_map.resolve_output(name))

    def set_input(self, name: str, value: torch.Tensor) -> None:
        names = self.port_map.shared_input_map.get(name) or (self.port_map.resolve_input(name),)
        for physical in names:
            super().set_input(physical, value)

        self._pending_inputs.add(self.port_map.resolve_input(name))

    def zero_input(self, name: str) -> None:
        names = self.port_map.shared_input_map.get(name) or (self.port_map.resolve_input(name),)
        for physical in names:
            super().zero_input(physical)
        self._pending_inputs.add(self.port_map.resolve_input(name))

    def copy_input_slice(self, name: str, axis: int, src_offset: int, dst_offset: int, length: int) -> None:
        if name in self.port_map.shared_input_map:
            for phys_name in self.port_map.shared_input_map[name]:
                self.model.copy_input_slice(phys_name, axis, src_offset, dst_offset, length)
            return
        super().copy_input_slice(self.port_map.resolve_input(name), axis, src_offset, dst_offset, length)

    def set_input_slice(self, name: str, axis: int, offset: int, value: torch.Tensor) -> None:
        names = self.port_map.shared_input_map.get(name) or (self.port_map.resolve_input(name),)
        for physical in names:
            super().set_input_slice(physical, axis, offset, value)
        self._pending_inputs.add(self.port_map.resolve_input(name))

    def get_output_slice(self, name: str, axis: int, offset: int, length: int) -> torch.Tensor:
        return super().get_output_slice(self.port_map.resolve_output(name), axis, offset, length)

    def set_runtime_input(self, name: str, value: Any) -> None:
        physical = self.port_map.resolve_input(name)
        super().set_runtime_input(physical, value)
        self._bound_inputs.add(physical)

    def output(self, name: str) -> torch.Tensor:
        return super().output(self.port_map.resolve_output(name))

    def run_named(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        outputs: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        selected = self._host_outputs if outputs is None else outputs
        try:
            self.require_inputs(tuple(inputs))
            supplied = {self.port_map.resolve_input(name) for name in inputs}
            supplied.update(self._pending_inputs)
            supplied.update(self._bound_inputs)
            missing = [
                name for name in self.port_map.positional_inputs if self.port_map.resolve_input(name) not in supplied
            ]
            if missing:
                raise ValueError(f"Missing Craft inputs: {missing}")
            return super().run_named(inputs, outputs=selected)
        finally:
            self._pending_inputs.clear()

    def forward(
        self,
        inputs: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
        *,
        outputs: Sequence[str] | None = None,
    ) -> list[torch.Tensor]:
        selected = self._host_outputs if outputs is None else outputs
        if not isinstance(inputs, Mapping):
            names = self.port_map.positional_inputs
            if not names:
                return super().forward(inputs, outputs=selected)
            if len(inputs) > len(names):
                self._pending_inputs.clear()
                raise ValueError(f"Expected Craft inputs {names}, got {len(inputs)} values")
            inputs = dict(zip(names[: len(inputs)], inputs, strict=True))
        result = self.run_named(inputs, outputs=selected)
        return [result[name] for name in selected]

    def reset_caches(self) -> None:
        """Zero all layer and shared state buffers on-device for a clean request."""
        for _, phys_name, _ in self.port_map.cache_ports:
            self.model.zero_input(phys_name)

    def bind_shared_caches(self, other: "CraftSession") -> None:
        """Share KV caches and rotate in-place recurrent state outputs with ``other``."""
        bindings = self.port_map.cache_bindings(other.port_map)
        for source, target in bindings:
            if self.input_shape(source) != other.input_shape(target) or self.input_dtype(source) != other.input_dtype(
                target
            ):
                raise ValueError(f"Incompatible device cache buffers {source} and {target}")
        self.share_inputs(other, bindings)


def load_session(
    hmm_path: str | Path,
    weight_manager: Any,
    *,
    ports_path: str | Path | None = None,
    dummy_inputs: Sequence[str] = (),
    dummy_all_caches: bool = False,
) -> HmSession:
    """Load an HMM using physical names or the supplied Craft port descriptor."""
    import tiiny_runtime

    if ports_path is None:
        hmm = Path(hmm_path)
        stem = hmm.name
        for suffix in ("_graph.strip.hmm", "_graph.hmm", ".strip.hmm", ".hmm"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        for candidate in (
            hmm.parent / "ports" / f"{stem}.json",
            hmm.with_suffix(".ports.json"),
            hmm.with_name(f"{stem}.ports.json"),
        ):
            if candidate.is_file():
                ports_path = candidate
                break
    port_map = PortMap.from_file(ports_path) if ports_path is not None else None
    selected_dummies = list(dummy_inputs)
    if dummy_all_caches and not selected_dummies and port_map is not None:
        selected_dummies = [phys for _, phys, _ in port_map.cache_ports]
    option = tiiny_runtime.Option(weight_manager)
    if selected_dummies:
        option.set_dummy_tensors(selected_dummies)
    model = tiiny_runtime.load(str(hmm_path), option=option)
    try:
        return CraftSession(model, port_map) if port_map is not None else HmSession(model)
    except BaseException:
        model.close()
        raise
