"""Publish materialized Craft build groups without importing compiler SDK objects."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from tiiny_export.core.diagnostics import current_run
from tiiny_export.core.display import active_display
from tiiny_export.core.io import write_json
from tiiny_export.core.publication import publish_files

from ..component_spec import (
    ArtifactRegistry,
    AssetSpec,
    ComponentSpec,
    CraftBuildGroup,
    CraftBundle,
    CraftComponent,
    CraftGraph,
    CraftWeightPackage,
)


def craft_build_groups(exporter) -> dict[str, CraftBuildGroup]:
    """Normalize every native component to the same build-group contract."""
    specs = {spec.name: spec for spec in exporter._build_component_specs()}
    groups, owners = {}, set()
    for group in exporter._build_craft_groups():
        if not group.components or group.name in groups or len(set(group.components)) != len(group.components):
            raise ValueError(f"invalid or duplicate Craft build group: {group.name}")
        if group.name in specs and group.name not in group.components:
            raise ValueError(f"Craft group shadows another component: {group.name}")
        for component in group.components:
            spec = specs.get(component)
            if spec is None or spec.kind != "craft" or not spec.enabled or component in owners:
                raise ValueError(f"invalid or multiply owned Craft component: {component}")
            owners.add(component)
        groups[group.name] = group
    for spec in specs.values():
        if spec.enabled and spec.kind == "craft" and spec.name not in owners:
            if spec.export_fn is None:
                raise ValueError(f"Craft component has no build implementation: {spec.name}")
            params = exporter._component_params(spec, None)
            params.pop("output_dir", None)
            configs = ("config.json",) if (Path(exporter.model_dir) / "config.json").is_file() else ()
            groups[spec.name] = CraftBuildGroup(spec.name, (spec.name,), spec.export_fn, params, configs)
    return groups


def craft_shared_cache_dir(exporter) -> Path:
    """Return the content-addressed Craft cache directory shared across output names."""
    override = os.environ.get("TIINY_CRAFT_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(exporter.project_root, exporter.work_dir, "_shared_cache", "craft").resolve()


def _group_params(exporter, group: CraftBuildGroup) -> dict:
    return {
        "model_dir": exporter.model_dir,
        "model_name": exporter.model_name,
        **group.params,
        "cache_dir": str(craft_shared_cache_dir(exporter)),
    }


@contextmanager
def _build_directory(destination: Path):
    """Keep successful and failed build inputs at the same semantic run path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    try:
        yield destination
    except BaseException as error:
        error.add_note(f"Failed Craft build retained at {destination}")
        raise


_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".nemo"})


def _checkpoint_files(model_dir: Path) -> dict[str, list[int]]:
    """Size and mtime of each weight file, so that replaced weights are not reused."""
    paths = [model_dir] if model_dir.is_file() else model_dir.rglob("*")
    files = {}
    for path in sorted(paths):
        if path.suffix in _WEIGHT_SUFFIXES and path.is_file():
            status = path.stat()
            name = path.name if path == model_dir else path.relative_to(model_dir).as_posix()
            files[name] = [status.st_size, status.st_mtime_ns]
    return files


def craft_request(exporter, spec: ComponentSpec) -> dict:
    """Match the complete group request, excluding scheduling and storage locations."""
    group = next(g for g in craft_build_groups(exporter).values() if spec.name in g.components)
    params = _group_params(exporter, group)
    params.update(
        build_group=group.name,
        components=group.components,
        buckets={
            s.name: [bucket.key for bucket in s.buckets]
            for s in exporter._build_component_specs()
            if s.name in group.components
        },
    )
    for key in ("output_dir", "cache_dir", "max_concurrent"):
        params.pop(key, None)
    params["checkpoint_configs"] = {
        relative: hashlib.sha256((Path(exporter.model_dir) / relative).read_bytes()).hexdigest()
        for relative in group.checkpoint_configs
    }
    params["checkpoint_files"] = _checkpoint_files(Path(exporter.model_dir))
    return json.loads(json.dumps(params, sort_keys=True))


_FILE_HASH_CACHE: dict[tuple[Path, int, int], bytes] = {}


def _cached_file_sha256(path: Path) -> bytes:
    status = path.stat()
    key = (path, status.st_mtime_ns, status.st_size)
    digest = _FILE_HASH_CACHE.get(key)
    if digest is None:
        digest = hashlib.sha256(path.read_bytes()).digest()
        _FILE_HASH_CACHE[key] = digest
    return digest


def _build_fingerprint(exporter) -> dict:
    """Check implementation and tool changes before skipping a completed build."""
    package = Path(__file__).resolve().parents[3]
    model = Path(inspect.getfile(type(exporter))).parent
    if model.name == "craft":
        model = model.parent
    roots = [
        package / "core",
        package / "exporters/common/craft",
        model,
    ]
    explicit_sources = [
        package / "exporters/common/component_spec.py",
        package / "exporters/common/component_pipeline.py",
        package / "exporters/common/text_exporter.py",
    ]
    for name in ("tiiny_craft", "tiiny_ir", "tcim", "mlir_hmcc"):
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            roots.extend(Path(path) for path in spec.submodule_search_locations)
    sources = {path.resolve() for root in roots for path in root.rglob("*.py")}
    sources.update(path.resolve() for path in explicit_sources if path.is_file())
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(str(path).encode())
        digest.update(_cached_file_sha256(path))
    binaries = {path.resolve() for root in roots for path in root.rglob("*.so*") if path.is_file()}
    try:
        from tiiny_ir.xh2.infra.toolchain import hdpl_root as _hdpl_root
        from tiiny_ir.xh2.infra.toolchain import tool_path as _tool_path
    except Exception:
        _tool_path = None
        _hdpl_root = None

    for name in ("hmcc-opt", "hdplc++", "hmcc-link", "llvm-ar", "llvm-nm", "llvm-objcopy", "mlir-opt"):
        resolved = _tool_path(name) if _tool_path is not None else None
        path = resolved if resolved and Path(resolved).is_file() else shutil.which(name)
        if path is not None:
            binaries.add(Path(path).resolve())

    hdpl_root_path: Path | None = None
    if "HDPL_PATH" in os.environ:
        hdpl_root_path = Path(os.environ["HDPL_PATH"])
    elif _hdpl_root is not None:
        try:
            hdpl_root_path = _hdpl_root()
        except RuntimeError:
            hdpl_root_path = None
    if hdpl_root_path is not None:
        binaries.update(
            path
            for folder in (hdpl_root_path / "lib/Primitive", hdpl_root_path / "include/Primitive")
            for path in folder.rglob("*")
            if path.is_file()
        )
        binaries.update((hdpl_root_path / "lib").glob("*hdplrt*"))
    return {
        "implementation": digest.hexdigest(),
        "tools": [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in sorted(binaries)],
        "environment": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith(("HMCC_", "HDPL", "ALWAYS_SHARDING", "TCIM_")) and key != "HMCC_SDK_DIAGNOSTICS"
        },
    }


def _local_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"missing or nonlocal Craft component file: {relative}")
    return path


def _validate_component(exporter, spec, component, package, root):
    keys = {key for key, _ in exporter._iter_component_invocations(spec)}
    if set(component.graphs) != keys:
        raise ValueError(f"Craft bundle must materialize every declared bucket exactly once: {spec.name}")
    for graph in component.graphs.values():
        _local_file(root, graph.hmm)
        _local_file(root, graph.ports)
    for target, source in component.assets.items():
        if Path(target).is_absolute() or ".." in Path(target).parts or not target:
            raise ValueError(f"invalid Craft runtime asset destination: {target}")
        _local_file(root, source)
    index_path = _local_file(root, package.index)
    data_path = _local_file(root, package.data)
    index = json.loads(index_path.read_text())
    if index.get("format_version") != 1 or _local_file(index_path.parent, index["binary_file"]) != data_path:
        raise ValueError("Craft weight index does not reference its declared binary")
    if "binary_size" in index and data_path.stat().st_size != index["binary_size"]:
        raise ValueError("incomplete Craft weight binary")


def _publish_craft_result(
    exporter,
    *,
    group: CraftBuildGroup,
    specs: tuple[ComponentSpec, ...],
    requests: dict[str, dict],
    fingerprint: dict,
    fresh: Path,
    result: CraftBundle,
) -> None:
    """Validate and atomically publish a materialized CraftBundle for ``group``."""
    root = Path(exporter.hmm_target_dir).resolve()
    if not isinstance(result, CraftBundle) or Path(result.directory).resolve() != fresh.resolve():
        raise TypeError("Craft build must return a CraftBundle in the requested fresh directory")
    if set(result.components) != set(group.components):
        raise ValueError("Craft build group must materialize every declared component exactly once")
    if {component.weight_package for component in result.components.values()} != set(result.weight_packages):
        raise ValueError("Craft components and shared weight packages must have explicit matching references")
    for spec in specs:
        component = result.components[spec.name]
        _validate_component(exporter, spec, component, result.weight_packages[component.weight_package], fresh)

    files: dict[str, Path] = {}

    def publish(source: str, target: Path) -> str:
        path = _local_file(fresh, source)
        relative = target.as_posix()
        if relative in files and files[relative] != path:
            raise ValueError(f"conflicting Craft package files: {relative}")
        files[relative] = path
        return relative

    def package_file(source: str, package_name: str) -> str:
        package = result.weight_packages[package_name]
        prefix = Path(group.name)
        if len(result.weight_packages) > 1:
            prefix /= package_name
        relative = Path(source).relative_to(Path(package.index).parent)
        return publish(source, prefix / relative)

    updated = ArtifactRegistry()
    updated.update_from_manifest(exporter.artifact_registry.to_manifest())
    for spec in specs:
        component = result.components[spec.name]
        package = result.weight_packages[component.weight_package]
        updated.record_craft_component(
            spec.name,
            hmms={key: package_file(graph.hmm, component.weight_package) for key, graph in component.graphs.items()},
            ports={key: package_file(graph.ports, component.weight_package) for key, graph in component.graphs.items()},
            assets={target: publish(path, Path(target)) for target, path in component.assets.items()},
            index=package_file(package.index, component.weight_package),
            data=package_file(package.data, component.weight_package),
            request=requests[spec.name],
            build_fingerprint=fingerprint,
            build_directory=str(fresh.parent),
        )
    previous = exporter.artifact_registry
    try:
        with publish_files(root, files, commit_paths=("artifacts.json",)):
            exporter.artifact_registry = updated
            exporter._save_artifact_manifest()
    except BaseException as error:
        exporter.artifact_registry = previous
        error.add_note(f"Craft build retained at {fresh}")
        raise


def run_craft_group(exporter, group: CraftBuildGroup) -> None:
    """Materialize and publish any native group, deferring compilation when the async Craft scheduler is active."""
    run = current_run()
    if run is None:
        raise RuntimeError("Craft stages require an active build run")
    destination = run.directory / "components" / group.name / "bundle"
    declarations = {spec.name: spec for spec in exporter._build_component_specs()}
    specs = tuple(declarations[name] for name in group.components)
    requests = {spec.name: craft_request(exporter, spec) for spec in specs}
    fingerprint = _build_fingerprint(exporter)
    if getattr(exporter, "_reuse_craft_stages", False) and all(
        not validate_craft_component(exporter, spec)
        and exporter.artifact_registry.get_craft_component(spec.name).get("build_fingerprint") == fingerprint
        for spec in specs
    ):
        previous_directory = exporter.artifact_registry.get_craft_component(specs[0].name).get("build_directory")
        if previous_directory is not None and Path(previous_directory).is_dir():
            alias = destination.parent
            alias.parent.mkdir(parents=True, exist_ok=True)
            alias.symlink_to(Path(previous_directory).resolve(), target_is_directory=True)
        run.document.setdefault("reused_stages", []).append(group.name)
        run.save()
        display = active_display()
        if display is not None:
            display.annotate_stage(group.name, outcome="reused", detail="cached")
        run.notify(
            f"[reuse] {group.name}; complete package files and build inputs match",
            terminal=display is None,
        )
        return

    scheduler = getattr(exporter, "_craft_scheduler", None)
    if scheduler is None:
        # Standalone fallback without async scheduler: preserve historical synchronous barrier.
        exporter._wait_all_tasks("Compilation failed before Craft component export")
        with _build_directory(destination) as fresh:
            write_json(
                fresh.parent / "request.json",
                dict(components=group.components, requests=requests, build_fingerprint=fingerprint),
            )
            previous_directory = run.component_directory
            run.component_directory = fresh.parent
            try:
                result = exporter._invoke_component_fn(
                    group.export_fn,
                    {**_group_params(exporter, group), "output_dir": str(fresh), "debug_dir": str(fresh.parent / "ir")},
                )
            finally:
                run.component_directory = previous_directory
            _publish_craft_result(
                exporter,
                group=group,
                specs=specs,
                requests=requests,
                fingerprint=fingerprint,
                fresh=fresh,
                result=result,
            )
        return

    from .pipeline import _DeferredCraftBuild, defer_craft_bundle_capture

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    write_json(
        destination.parent / "request.json",
        dict(components=group.components, requests=requests, build_fingerprint=fingerprint),
    )
    previous_directory = run.component_directory
    run.component_directory = destination.parent
    submission = None
    result = None
    try:
        with defer_craft_bundle_capture():
            result = exporter._invoke_component_fn(
                group.export_fn,
                {
                    **_group_params(exporter, group),
                    "output_dir": str(destination),
                    "debug_dir": str(destination.parent / "ir"),
                },
            )
    except _DeferredCraftBuild as deferred:
        submission = deferred.submission
    except BaseException as error:
        error.add_note(f"Failed Craft build retained at {destination}")
        raise
    finally:
        run.component_directory = previous_directory

    if submission is None:
        # Custom export_fn that returned a CraftBundle synchronously without CraftExportPipeline.
        _publish_craft_result(
            exporter,
            group=group,
            specs=specs,
            requests=requests,
            fingerprint=fingerprint,
            fresh=destination,
            result=result,
        )
        return

    def _on_complete(bundle: CraftBundle) -> None:
        _publish_craft_result(
            exporter,
            group=group,
            specs=specs,
            requests=requests,
            fingerprint=fingerprint,
            fresh=destination,
            result=bundle,
        )

    def _on_error(error: BaseException) -> None:
        error.add_note(f"Failed Craft build retained at {destination}")

    display = active_display()
    if display is not None:
        n_graphs = len(submission.specs)
        unit = "graph" if n_graphs == 1 else "graphs"
        display.annotate_stage(group.name, outcome="queued", detail=f"{n_graphs} {unit} queued")

    scheduler.enqueue_group(
        group_name=group.name,
        pipeline=submission.pipeline,
        specs=submission.specs,
        resolvers=submission.resolvers,
        cache_dir=submission.cache_dir,
        ir_root=submission.ir_root,
        output_dir=submission.output_dir,
        emit_ir=submission.emit_ir,
        bundle_kwargs=dict(submission.bundle_kwargs),
        on_complete=_on_complete,
        on_error=_on_error,
        cache_fingerprint=fingerprint,
    )


def validate_craft_component(exporter, spec: ComponentSpec) -> list[str]:
    metadata = exporter.artifact_registry.get_craft_component(spec.name)
    if metadata is None:
        return [f"{spec.name}: missing materialized Craft component"]
    if metadata["request"] != craft_request(exporter, spec):
        return [f"{spec.name}: Craft build settings/checkpoint configuration differ; rerun this stage"]
    package = exporter.artifact_registry.get_weight_packages().get(spec.name)
    if package is None:
        return [f"{spec.name}: missing Craft weight package"]
    root = Path(exporter.hmm_target_dir).resolve()
    component = CraftComponent(
        {
            key: CraftGraph(path, exporter.artifact_registry.get_craft_port(spec.name, key))
            for key, path in exporter.artifact_registry.get_hmm_map(spec.name).items()
        },
        "weights",
        metadata["assets"],
    )
    try:
        _validate_component(exporter, spec, component, CraftWeightPackage(package["index"], package["data"]), root)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return [f"{spec.name}: invalid materialized Craft component ({error})"]
    return []


def copy_craft_assets(exporter, spec: ComponentSpec) -> None:
    metadata = exporter.artifact_registry.get_craft_component(spec.name)
    if metadata is None:
        raise RuntimeError(
            f"Cannot build complete runtime config because required artifacts are missing: {spec.name}. "
            "Run the missing stages first."
        )
    for target, path in metadata["assets"].items():
        if path == target:
            continue
        exporter._copy_component_asset(
            AssetSpec(
                source_name=str(Path(exporter.hmm_target_dir) / path),
                target_name=target,
                required=True,
            )
        )
