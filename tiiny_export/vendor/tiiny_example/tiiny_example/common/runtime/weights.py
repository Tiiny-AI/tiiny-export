from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def install_weight_packages(
    config: Mapping[str, Any],
    model_dir: str | Path,
    weight_manager: Any,
    *,
    components: Sequence[str] | None = None,
) -> list[str]:
    """Install ``weight_manifests`` and ``weight_packages`` entries from ``config``."""
    import tiiny_runtime

    root = Path(model_dir).expanduser().resolve()
    manifests: dict[str, Any] = {}
    for key in ("weight_packages", "weight_manifests"):
        mapping = config.get(key)
        if isinstance(mapping, Mapping):
            manifests.update(mapping)
    if config.get("vision_weight_package_path") and "vision_encoder" not in manifests:
        manifests["vision_encoder"] = config["vision_weight_package_path"]

    installed: list[str] = []
    seen_paths: set[Path] = set()

    def _install_one(component: str, rel_path: str | Path) -> None:
        path = Path(rel_path)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing weight manifest for component {component!r}: {path}")
        if path in seen_paths:
            return
        seen_paths.add(path)
        with tiiny_runtime.WeightPackage(str(path)) as package:
            package.install(weight_manager)
        installed.append(component)

    if manifests:
        selected = list(manifests.keys()) if components is None else [c for c in components if c in manifests]
        for component in selected:
            rel_path = manifests[component]
            if rel_path:
                _install_one(component, rel_path)
        return installed

    single_package = config.get("weight_package_path")
    if components is None and single_package:
        _install_one("default", single_package)

    return installed


@contextmanager
def installed_weights(path: str | Path, manager: Any):
    """Own one stage's installation, leaving the caller's manager alive."""
    import tiiny_runtime

    with tiiny_runtime.WeightPackage(str(path)) as package:
        package.install(manager, package.hashes)
        try:
            yield
        finally:
            package.uninstall(manager, package.hashes)
