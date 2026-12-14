"""
A fixed exported graph: metadata is read once; device resources are opened per stage.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from tiiny_example.common.runtime.craft import load_session
from tiiny_example.common.runtime.ports import PortMap, craft_ports_path
from tiiny_example.common.runtime.session import HmSession
from tiiny_example.common.runtime.weights import installed_weights


def load_graph_session(
    path: str | Path,
    manager: Any,
    *,
    ports: PortMap | None = None,
    cache_names: tuple[str, ...] = (),
    shared: bool = False,
    check_finite: bool = False,
) -> HmSession:
    """Open a physical image graph and exclude its device-only ports from host inputs."""
    if ports is None and (ports_path := craft_ports_path(path)):
        ports = PortMap.from_file(ports_path)
    session = load_session(path, manager, dummy_inputs=cache_names if shared else ())
    try:
        scratch = {"sdk_scratch"}.intersection(session.input_names)
        if ports is not None:
            session.require_inputs(ports.physical_inputs)
            session.require_outputs(ports.physical_outputs)
            scratch.update(ports.scratch_ports)
        for name in scratch:
            session.zero_input(name)
        session.required_inputs = tuple(n for n in session.input_names if n not in scratch and n not in cache_names)
        session.check_finite = check_finite
        return session
    except BaseException:
        session.close()
        raise


class Graph:
    def __init__(self, path: str | Path, weights: str | Path) -> None:
        import tiiny_runtime

        self.path, self.weights = str(path), str(weights)
        info = json.loads(tiiny_runtime.load_model_info(self.path))
        self.ports_path = craft_ports_path(self.path)
        self.ports = PortMap.from_file(self.ports_path) if self.ports_path else None
        scratch = {"sdk_scratch"}
        caches = {t["name"] for t in info["input"] if "cache_input" in t["name"]}
        if self.ports is not None:
            scratch.update(self.ports.scratch_ports)
            caches.update(name for _, name, _ in self.ports.cache_ports)
        self.cache_names = tuple(t["name"] for t in info["input"] if t["name"] in caches)
        info["input"] = [t for t in info["input"] if t["name"] not in scratch | caches]
        self._physical_names = tuple(t["name"] for t in info["input"])
        logical = {v: k for k, v in self.ports.input_map.items()} if self.ports else {}
        self.input_names = tuple(logical.get(name, name) for name in self._physical_names)
        self.input_shapes = tuple(tuple(t["shape"]) for t in info["input"])
        self.output_shapes = tuple(tuple(t["shape"]) for t in info["output"])
        self.output_names = tuple(t["name"] for t in info["output"])
        self._resources = ExitStack()
        self.manager = self._session = None

    def load(self, manager: Any = None, cache_source: Graph | None = None) -> Self:
        import tiiny_runtime

        if self._session is not None:
            raise RuntimeError(f"Graph already loaded: {self.path}")
        with ExitStack() as resources:
            if manager is None:
                manager = tiiny_runtime.WeightManager(0)
                resources.callback(manager.close)
                resources.enter_context(installed_weights(self.weights, manager))
            session = load_graph_session(
                self.path,
                manager,
                ports=self.ports,
                cache_names=self.cache_names,
                shared=cache_source is not None,
            )
            resources.callback(session.close)
            if session.required_inputs != self._physical_names:
                raise ValueError(f"{self.path}: loaded inputs disagree with graph metadata")
            if cache_source is not None:
                if cache_source._session is None:
                    raise ValueError("Cache source must be loaded")
                cache_source._session.share_caches(session, self.cache_names)
            self.manager = manager
            self._session = session
            self._resources = resources.pop_all()
        return self

    def __call__(self, *inputs: torch.Tensor) -> list[torch.Tensor]:
        if self._session is None:
            raise RuntimeError(f"Graph is not loaded: {self.path}")
        if len(inputs) != len(self.input_names):
            raise ValueError(f"{self.path}: expected {self.input_names}, got {len(inputs)} inputs")
        outputs = self._session.run_named(dict(zip(self._physical_names, inputs, strict=True)))
        return [outputs[name].float() for name in self.output_names]

    def close(self) -> None:
        self._session = self.manager = None
        self._resources.close()

    def __enter__(self) -> Self:
        return self.load()

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass
class TokenBucket:
    tokens: int
    graph: Graph
    dynamic_tokens: bool = False
    token_order: tuple[str, ...] = ()


def select_bucket(buckets, tokens):
    for bucket in sorted(buckets, key=lambda b: b.tokens):
        if tokens <= bucket.tokens:
            return bucket
    raise ValueError(f"No exported bucket fits {tokens} tokens")
