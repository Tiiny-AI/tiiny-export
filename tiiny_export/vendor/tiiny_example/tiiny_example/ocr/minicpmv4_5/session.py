"""Small named-input wrapper around the Tiiny Lite runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from tiiny_example.common.session import (  # noqa: F401
    CraftSession,
    PortMap,
    install_weight_packages,
    load_session,
)


def _load_tcim():
    """Import the installed ``tcim_lite`` runtime (provided by ``tiiny-runtime-base``)."""
    import tcim_lite as tcim

    return tcim


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            value = value.cpu()
        return value.detach().contiguous().numpy()
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    return np.ascontiguousarray(np.asarray(value))


class HmSession:
    """Runtime session with explicit name-based input and output access."""

    def __init__(self, model: Any):
        self.model = model
        self._input_names = [model.get_input_name(i) for i in range(model.get_num_inputs())]
        self._output_names = [model.get_output_name(i) for i in range(model.get_num_outputs())]

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self._input_names)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self._output_names)

    def has_input(self, name: str) -> bool:
        return name in self._input_names

    def has_output(self, name: str) -> bool:
        return name in self._output_names

    def input_shape(self, name: str) -> tuple[int, ...]:
        if not self.has_input(name):
            raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")
        return tuple(self.model.get_input_info(name).shape)

    def input_dtype(self, name: str) -> np.dtype:
        if not self.has_input(name):
            raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")
        return np.dtype(self.model.get_input_info(name).dtype)

    def output_shape(self, name: str) -> tuple[int, ...]:
        if not self.has_output(name):
            raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")
        return tuple(self.model.get_output_info(name).shape)

    def output_dtype(self, name: str) -> np.dtype:
        if not self.has_output(name):
            raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")
        return np.dtype(self.model.get_output_info(name).dtype)

    def require_inputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_input(name)]
        if missing:
            raise RuntimeError(f"HMM is missing inputs {missing}; available={self._input_names}")

    def require_outputs(self, names: Sequence[str]) -> None:
        missing = [name for name in names if not self.has_output(name)]
        if missing:
            raise RuntimeError(f"HMM is missing outputs {missing}; available={self._output_names}")

    def set_input(self, name: str, value: Any) -> None:
        if not self.has_input(name):
            raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")
        self.model.set_input(name, _as_numpy(value))

    def set_runtime_input(self, name: str, value: Any) -> None:
        """Set an already allocated runtime tensor, such as a shared KV cache."""
        if not self.has_input(name):
            raise KeyError(f"Unknown HMM input {name!r}; available={self._input_names}")
        self.model.set_input(name, value)

    def run_named(self, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        for name, value in inputs.items():
            self.set_input(name, value)
        self.model.run()
        self.model.sync()
        return {name: self.output(name) for name in self._output_names}

    def output(self, name: str) -> torch.Tensor:
        if not self.has_output(name):
            raise KeyError(f"Unknown HMM output {name!r}; available={self._output_names}")
        value = self.model.get_output(name).numpy()
        return torch.from_numpy(np.asarray(value))


def new_weight_manager() -> Any:
    tcim = _load_tcim()
    return tcim.runtime.WeightManager(0)


def load_hm_session(
    path: str,
    weight_manager: Any,
    *,
    dummy_inputs: Sequence[str] = (),
) -> HmSession:
    tcim = _load_tcim()
    option = tcim.runtime.Option(weight_manager)
    if dummy_inputs:
        option.set_dummy_tensors(list(dummy_inputs))
    return HmSession(tcim.runtime.load(path, option=option))
