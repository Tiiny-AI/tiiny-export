"""Component specification and artifact registry for exporter pipelines.

Provides dataclasses that declare what a component exports, what assets it
copies, and what shape buckets it supports. An ArtifactRegistry records the
resulting Craft HMM / CPU ONNX paths so downstream stages (config-builder,
packaging) can operate on keyed artifacts without ad-hoc instance variables.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Literal


# ---------------------------------------------------------------------------
# Spec dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BucketSpec:
    """A single shape bucket for a component export.

    ``key`` is used as the dictionary key when recording exported artifacts.
    ``params`` is forwarded to the component export function (e.g.
    ``{"input_seq_len": 4096}``).
    """

    key: str | int
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AssetSpec:
    """A file asset that should be copied into the model output directory.

    ``source_name`` is resolved relative to the exporter's working directory or
    model directory (depending on context). ``target_name`` is the destination
    filename inside the output directory. ``required`` controls whether a
    missing source file is a hard error.
    """

    source_name: str
    target_name: str = ""
    required: bool = False

    def __post_init__(self):
        if not self.target_name:
            object.__setattr__(self, "target_name", self.source_name)


@dataclass(frozen=True)
class CraftGraph:
    """One runtime graph and its matching port metadata, relative to the bundle."""

    hmm: str
    ports: str


@dataclass(frozen=True)
class CraftWeightPackage:
    """A shared materialized weight package, relative to the bundle."""

    index: str
    data: str


@dataclass(frozen=True)
class CraftComponent:
    """Logical component artifacts with an explicit shared-weight reference."""

    graphs: dict[str | int, CraftGraph]
    weight_package: str
    assets: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CraftBundle:
    """The sole materialization result for native build groups of any size."""

    directory: str
    components: dict[str, CraftComponent]
    weight_packages: dict[str, CraftWeightPackage]


@dataclass(frozen=True)
class CraftBuildGroup:
    """A stage whose components share a build and publication boundary."""

    name: str
    components: tuple[str, ...]
    export_fn: Callable[..., CraftBundle]
    params: dict[str, Any] = field(default_factory=dict)
    checkpoint_configs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComponentSpec:
    """Declares one export artifact (or runtime-only component).

    Attributes:
        name: Stable key used to identify the component across the pipeline.
        kind: ``"craft"``, ``"cpu_onnx"``, or ``"runtime"``.
        export_fn: Callable that runs the export and returns the output path(s)
            or ``CraftBundle``. May be ``None`` for runtime-only components or
            Craft components owned by a ``CraftBuildGroup``.
        params: Static keyword arguments forwarded to every invocation of
            ``export_fn``.
        buckets: Ordered sequence of bucket specs. When empty the export is
            called once with the static ``params`` only.
        assets: Files that should be copied into the output directory after
            the component is exported.
        enabled: When ``False`` the pipeline runner silently skips this
            component.
    """

    name: str
    kind: Literal["craft", "cpu_onnx", "runtime"] = "craft"
    export_fn: Callable[..., str | list[str] | CraftBundle] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    buckets: tuple[BucketSpec, ...] = ()
    assets: tuple[AssetSpec, ...] = ()
    enabled: bool = True


# ---------------------------------------------------------------------------
# Artifact registry
# ---------------------------------------------------------------------------

class ArtifactRegistry:
    """Keyed registry for exported artifacts, with manifest round-tripping."""

    MANIFEST_VERSION = 1

    def __init__(self) -> None:
        self._onnx: dict[str, dict[Any, str]] = {}
        self._hmm: dict[str, dict[Any, str]] = {}
        self._raw_hmm: dict[str, dict[Any, str]] = {}
        self._cpu_onnx: list[str] = []
        self._weight_packages: dict[str, dict[str, str]] = {}
        self._craft: dict[str, dict[str, Any]] = {}

    # -- recording -----------------------------------------------------------

    def record_onnx(self, component: str, key: Any, path: str) -> None:
        """Record one CPU ONNX path for *component* under *key*."""
        self._onnx.setdefault(component, {})[key] = path
        self._craft.pop(component, None)

    def record_craft_component(
        self,
        component: str,
        *,
        hmms: dict,
        ports: dict,
        assets: dict,
        index: str,
        data: str,
        request: dict,
        build_fingerprint: dict | None = None,
        build_directory: str | None = None,
    ) -> None:
        """Replace one component atomically without inventing an ONNX or embedded HMM."""
        if not hmms or hmms.keys() != ports.keys():
            raise ValueError("Craft graphs and port metadata must cover the same buckets")
        self._onnx.pop(component, None)
        self._hmm[component] = dict(hmms)
        self._raw_hmm[component] = dict(hmms)
        self.record_weight_package(component, index=index, data=data)
        self._craft[component] = copy.deepcopy(
            {
                "ports": [{"key": self._manifest_key(key), "path": path} for key, path in ports.items()],
                "assets": assets,
                "request": request,
            }
        )
        if build_fingerprint is not None:
            self._craft[component]["build_fingerprint"] = copy.deepcopy(build_fingerprint)
        if build_directory is not None:
            self._craft[component]["build_directory"] = build_directory

    def get_craft_component(self, component: str) -> dict[str, Any] | None:
        return copy.deepcopy(self._craft.get(component))

    def get_craft_port(self, component: str, key: Any) -> str | None:
        for item in self._craft.get(component, {}).get("ports", []):
            if self._parse_manifest_key(item["key"]) == key:
                return item["path"]
        return None

    def record_weight_package(self, component: str, *, index: str, data: str) -> None:
        """Record the external package needed by a component's active graphs."""
        self._weight_packages[component] = {"index": index, "data": data}

    def get_weight_manifests(self, components: tuple[str, ...]) -> dict[str, str]:
        """Return a complete external package mapping, or an empty mapping."""
        if not self._weight_packages:
            return {}
        missing = set(components) - self._weight_packages.keys()
        if missing:
            raise RuntimeError(f"Missing external weight packages: {sorted(missing)}")
        return {component: self._weight_packages[component]["index"] for component in components}

    def get_weight_packages(self) -> dict[str, dict[str, str]]:
        return copy.deepcopy(self._weight_packages)

    def record_cpu_onnx(self, path: str) -> None:
        """Record a CPU ONNX path (no per-key structure)."""
        if path not in self._cpu_onnx:
            self._cpu_onnx.append(path)

    # -- querying ------------------------------------------------------------

    def get_onnx(self, component: str, key: Any) -> str | None:
        return self._onnx.get(component, {}).get(key)

    def get_hmm(self, component: str, key: Any) -> str | None:
        return self._hmm.get(component, {}).get(key)

    def get_onnx_map(self, component: str) -> dict[Any, str]:
        return dict(self._onnx.get(component, {}))

    def get_hmm_map(self, component: str) -> dict[Any, str]:
        return dict(self._hmm.get(component, {}))

    def list_components(self) -> list[str]:
        """Return all component names that have recorded artifacts, in insertion order."""
        seen: dict[str, None] = {}
        for source in (self._onnx, self._hmm, self._raw_hmm):
            for name in source:
                seen.setdefault(name, None)
        return list(seen)

    def list_cpu_onnx(self) -> list[str]:
        return list(self._cpu_onnx)

    # -- iteration -----------------------------------------------------------

    def iter_onnx(self) -> list[tuple[str, Any, str]]:
        """Yield ``(component, key, onnx_path)`` for every recorded ONNX artifact."""
        result: list[tuple[str, Any, str]] = []
        for comp, entries in self._onnx.items():
            for key, path in entries.items():
                result.append((comp, key, path))
        return result

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return a JSON-friendly active-HMM snapshot."""
        return {comp: copy.deepcopy(entries) for comp, entries in self._hmm.items()}

    # -- manifest ------------------------------------------------------------

    @staticmethod
    def _manifest_key(key: Any) -> dict[str, Any]:
        if isinstance(key, bool):
            return {"type": "bool", "value": key}
        if isinstance(key, int):
            return {"type": "int", "value": key}
        if key is None:
            return {"type": "none", "value": None}
        return {"type": "str", "value": str(key)}

    @staticmethod
    def _parse_manifest_key(data: dict[str, Any]) -> Any:
        key_type = data.get("type", "str")
        value = data.get("value")
        if key_type == "int":
            return int(value)
        if key_type == "bool":
            return bool(value)
        if key_type == "none":
            return None
        return str(value)

    def to_manifest(self, *, model_type: str | None = None, model_name: str | None = None) -> dict[str, Any]:
        components: dict[str, list[dict[str, Any]]] = {}
        for component in self.list_components():
            keys: dict[Any, None] = {}
            for source in (self._onnx, self._hmm, self._raw_hmm):
                for key in source.get(component, {}):
                    keys.setdefault(key, None)
            entries: list[dict[str, Any]] = []
            for key in keys:
                raw_hmm = self._raw_hmm.get(component, {}).get(key)
                active_hmm = self.get_hmm(component, key)
                entry = {
                    "key": self._manifest_key(key),
                    "onnx": self.get_onnx(component, key),
                    "raw_hmm": raw_hmm,
                    "active_hmm": active_hmm,
                }
                if active_hmm and str(active_hmm).endswith(".strip.hmm"):
                    entry["stripped_hmm"] = active_hmm
                entries.append(entry)
            components[component] = entries
        manifest = {
            "version": self.MANIFEST_VERSION,
            "model_type": model_type,
            "model_name": model_name,
            "components": components,
            "cpu_onnx": list(self._cpu_onnx),
            "weight_packages": self.get_weight_packages(),
        }
        if self._craft:
            manifest["craft_components"] = copy.deepcopy(self._craft)
        return manifest

    def update_from_manifest(self, manifest: dict[str, Any]) -> None:
        for component, entries in manifest.get("components", {}).items():
            for entry in entries:
                key = self._parse_manifest_key(entry.get("key", {"type": "str", "value": "__default__"}))
                onnx_path = entry.get("onnx")
                raw_hmm = entry.get("raw_hmm")
                active_hmm = entry.get("active_hmm") or entry.get("hmm") or raw_hmm
                if onnx_path:
                    self.record_onnx(component, key, onnx_path)
                if raw_hmm:
                    self._raw_hmm.setdefault(component, {})[key] = raw_hmm
                if active_hmm:
                    self._hmm.setdefault(component, {})[key] = active_hmm
                    self._raw_hmm.setdefault(component, {}).setdefault(key, active_hmm)
        for component, package in manifest.get("weight_packages", {}).items():
            self.record_weight_package(component, index=package["index"], data=package["data"])
        for component, metadata in manifest.get("craft_components", {}).items():
            self.record_craft_component(
                component,
                hmms=self.get_hmm_map(component),
                ports={self._parse_manifest_key(item["key"]): item["path"] for item in metadata["ports"]},
                assets=metadata["assets"],
                request=metadata["request"],
                build_fingerprint=metadata.get("build_fingerprint"),
                build_directory=metadata.get("build_directory"),
                **self._weight_packages[component],
            )
        for path in manifest.get("cpu_onnx", []):
            self.record_cpu_onnx(path)
