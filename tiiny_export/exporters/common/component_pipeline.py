"""Spec-driven component pipeline exporter.

Builds on :class:`BaseExporter` to run a sequence of :class:`ComponentSpec`
definitions and :class:`CraftBuildGroup` materializations, record artifacts in
an :class:`ArtifactRegistry`, and feed the registry to config builders and
postprocessing steps.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from typing import Any, Callable

from tiiny_export.core.io import write_json
from tiiny_export.core.progress import ProgressPrinter
from tiiny_export.exporters.base_exporter import BaseExporter
from tiiny_export.exporters.common.component_spec import (
    ArtifactRegistry,
    AssetSpec,
    ComponentSpec,
    CraftBundle,
)


progress = ProgressPrinter(__name__)


class BaseComponentPipelineExporter(BaseExporter):
    """An exporter whose pipeline is declared via :class:`ComponentSpec` items."""

    # Generated assets or source metadata required by _build_config().
    # Craft and CPU ONNX artifacts are always declared through ComponentSpec.
    config_runtime_dependencies: tuple[str, ...] = ()
    config_sidecar_paths: dict[str, str] = {}

    def __init__(self, *, model_dir: str, project_root: str, work_dir: str, output_dir: str) -> None:
        super().__init__(
            model_dir=model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )
        self.artifact_registry = ArtifactRegistry()
        self._require_complete_config = True
        self._craft_scheduler: Any | None = None

    def _wait_all_tasks(self, error_message: str) -> None:
        del error_message
        if self._craft_scheduler is None or not self._craft_scheduler.has_work():
            return
        try:
            self._craft_scheduler.wait_all()
        except BaseException as exc:
            if self._craft_scheduler.has_work():
                self._craft_scheduler.cancel_all(exc)
            raise

    def _finalize_pipeline(self) -> None:
        active_exc = sys.exc_info()[1]
        interrupted = isinstance(active_exc, (KeyboardInterrupt, SystemExit))
        try:
            if self._craft_scheduler is not None and self._craft_scheduler.has_work():
                if interrupted:
                    self._craft_scheduler.cancel_all(active_exc)
                else:
                    try:
                        self._wait_all_tasks("Compilation tasks failed during cleanup")
                    except Exception:
                        if active_exc is None:
                            raise
        finally:
            self._craft_scheduler = None
            super()._finalize_pipeline()

    # -- artifact manifest --------------------------------------------------

    def _artifact_manifest_path(self) -> str:
        return os.path.join(self.hmm_target_dir, "artifacts.json")

    def _load_artifact_manifest(self, *, required: bool = False) -> None:
        path = self._artifact_manifest_path()
        if not os.path.isfile(path):
            if required:
                raise FileNotFoundError(f"Artifact manifest not found: {path}")
            return
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.artifact_registry.update_from_manifest(manifest)
        progress.info("[manifest] Loaded artifact manifest: %s", path)

    def _save_artifact_manifest(self) -> None:
        path = self._artifact_manifest_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        manifest = self.artifact_registry.to_manifest(
            model_type=str(getattr(self, "model_type", "")) or None,
            model_name=self.model_name,
        )
        write_json(path, manifest, indent=4, ensure_ascii=True)
        progress.info("[manifest] Write artifact manifest: %s", path)

    def _validate_required_artifacts(self) -> None:
        missing: list[str] = []

        def _resolve_artifact_path(path: str | None) -> str | None:
            if not path:
                return None
            if os.path.isabs(path):
                return path
            return os.path.join(self.hmm_target_dir, path)

        for spec in self._build_component_specs():
            if not spec.enabled:
                continue
            if spec.kind == "runtime":
                for asset in spec.assets:
                    if asset.required and not os.path.isfile(self._asset_source_path(asset)):
                        missing.append(f"{spec.name} asset {asset.source_name}")
                continue
            for key, _ in self._iter_component_invocations(spec):
                if spec.kind == "craft":
                    artifact_path = self.artifact_registry.get_hmm(spec.name, key)
                    suffix = ".hmm"
                elif spec.kind == "cpu_onnx":
                    artifact_path = self.artifact_registry.get_onnx(spec.name, key)
                    suffix = ".onnx"
                else:
                    continue

                resolved_path = _resolve_artifact_path(artifact_path)
                if not resolved_path or not os.path.isfile(resolved_path):
                    missing.append(
                        f"{spec.name}[{key}]{suffix}"
                        + (f" ({resolved_path})" if resolved_path else "")
                    )
            if spec.kind == "craft":
                from .craft.build import validate_craft_component

                missing.extend(validate_craft_component(self, spec))
        for component, package in self.artifact_registry.get_weight_packages().items():
            for kind, path in package.items():
                resolved_path = _resolve_artifact_path(path)
                if not resolved_path or not os.path.isfile(resolved_path):
                    missing.append(f"{component} weight {kind} ({resolved_path})")
        if missing:
            manifest_path = self._artifact_manifest_path()
            raise RuntimeError(
                "Cannot build complete runtime config because required artifacts are missing: "
                + ", ".join(missing)
                + f". Run the missing stages first or provide a complete manifest at {manifest_path}."
            )

    def run_export_pipeline(
        self,
        *,
        skip_postprocess: bool = False,
        skip_stages: set[str] | None = None,
        include_stages: set[str] | None = None,
        package_only: bool = False,
        load_manifest: bool = False,
        reuse_artifacts: bool = False,
        require_manifest: bool = False,
        require_complete_config: bool = True,
    ) -> None:
        self._require_complete_config = require_complete_config
        has_craft = any(spec.enabled and spec.kind == "craft" for spec in self._build_component_specs())
        self._reuse_craft_stages = reuse_artifacts or not include_stages
        if has_craft and not package_only:
            from .craft.scheduler import CraftAsyncScheduler

            self._craft_scheduler = CraftAsyncScheduler(self, max_concurrent=self.max_concurrent)
        else:
            self._craft_scheduler = None
        if has_craft or load_manifest or package_only or include_stages or skip_stages:
            self._load_artifact_manifest(required=require_manifest or package_only)
        super().run_export_pipeline(
            skip_postprocess=skip_postprocess,
            skip_stages=skip_stages,
            include_stages=include_stages,
            package_only=package_only,
        )

    # -- subclasses override ------------------------------------------------

    def _build_component_specs(self) -> list[ComponentSpec]:
        """Return the ordered list of component specs for the model family."""
        return []

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        """Build the runtime ``config.json`` dictionary from recorded artifacts."""
        raise NotImplementedError("Subclasses must implement _build_config()")

    def _config_filename(self) -> str:
        """Return the config file name (default ``"config.json"``)."""
        return "config.json"

    # -- pipeline stages ----------------------------------------------------

    def _build_stages(self):
        """Build pipeline stages from component specs.

        Ungrouped compute components become individual stages. Members of a
        native build group share one stage. Runtime-only components are skipped.
        """
        from tiiny_export.core.pipeline import PipelineStage

        from .craft.build import craft_build_groups, run_craft_group

        specs = self._build_component_specs()
        stages: list[PipelineStage] = []
        groups = craft_build_groups(self)
        owners = {component: group for group in groups.values() for component in group.components}
        emitted = set()

        for spec in specs:
            if not spec.enabled or spec.kind == "runtime":
                continue
            if spec.name in owners:
                group = owners[spec.name]
                if group.name not in emitted:
                    stages.append(
                        PipelineStage(
                            name=group.name,
                            enabled=True,
                            run_fn=lambda group=group: run_craft_group(self, group),
                        )
                    )
                    emitted.add(group.name)
                continue
            stages.append(
                PipelineStage(
                    name=spec.name,
                    enabled=True,
                    run_fn=self._make_component_stage(spec),
                )
            )

        return stages

    def _build_craft_groups(self):
        """Optional native build groups spanning several logical components."""
        return []

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        """Return model-owned asset-copy steps in execution order."""
        return []

    def _relative_path(self, path: str) -> str:
        """Return *path* relative to ``self.hmm_target_dir`` when it is absolute."""
        return os.path.relpath(path, self.hmm_target_dir) if os.path.isabs(path) else path

    def _weight_manifests(self, registry: ArtifactRegistry, components: tuple[str, ...]) -> dict[str, str]:
        """Return output-relative ``weight_manifests`` for *components*."""
        return {
            component: self._relative_path(path)
            for component, path in registry.get_weight_manifests(components).items()
        }

    def _build_post_steps(self) -> list[Callable[[], None]]:
        """Build postprocessing steps: model steps, runtime assets, config."""
        steps: list[Callable[[], None]] = self._build_model_post_steps()

        def _copy_runtime_assets_step() -> None:
            for spec in self._build_component_specs():
                if spec.enabled and spec.kind == "runtime":
                    for asset in spec.assets:
                        self._copy_component_asset(asset)
                elif spec.enabled and spec.kind == "craft":
                    from .craft.build import copy_craft_assets

                    copy_craft_assets(self, spec)

        _copy_runtime_assets_step.__name__ = "_copy_runtime_assets"
        steps.append(_copy_runtime_assets_step)

        def _write_config_step() -> None:
            if self._require_complete_config:
                self._validate_required_artifacts()
            config = self._build_config(self.artifact_registry)
            for field, relative_path in self.config_sidecar_paths.items():
                if field in config:
                    document = config.pop(field)
                    if not isinstance(document, dict):
                        raise ValueError(f"Component configuration {field} must be an object")
                    os.makedirs(os.path.dirname(os.path.join(self.hmm_target_dir, relative_path)), exist_ok=True)
                    self._write_json_config(document, filename=relative_path)
            self._write_json_config(config, filename=self._config_filename())

        _write_config_step.__name__ = "_write_config"
        steps.append(_write_config_step)

        def _save_manifest_step() -> None:
            self._save_artifact_manifest()

        _save_manifest_step.__name__ = "_write_artifact_manifest"
        steps.append(_save_manifest_step)

        return steps

    # -- component stage runner ---------------------------------------------

    def _make_component_stage(self, spec: ComponentSpec) -> Callable[[], None]:
        """Return a callable that runs one component spec as a pipeline stage."""

        def _run() -> None:
            self._run_component(spec)

        _run.__name__ = f"_run_{spec.name}"
        return _run

    def _run_component(self, spec: ComponentSpec) -> None:
        """Export and copy assets for a single component spec."""
        if spec.kind == "craft":
            from .craft.build import craft_build_groups, run_craft_group

            run_craft_group(self, craft_build_groups(self)[spec.name])
            return
        all_onnx: list[str] = []

        for key, params in self._iter_component_invocations(spec):
            onnx_files = self._as_onnx_files(self._call_export_fn(spec, params))
            missing_outputs = [path for path in onnx_files if not os.path.isfile(path)]
            if missing_outputs:
                raise FileNotFoundError(
                    "Component export did not produce declared artifact(s): "
                    + ", ".join(missing_outputs)
                )
            all_onnx.extend(onnx_files)
            for onnx_path in onnx_files:
                self._record_component_artifact(spec, key, onnx_path)
            self._save_artifact_manifest()

        if spec.kind == "cpu_onnx" and all_onnx:
            self._copy_onnx_files_to_target(source_dir="", expected_files=all_onnx)

        for asset in spec.assets:
            self._copy_component_asset(asset)

        self._save_artifact_manifest()

    # -- helpers ------------------------------------------------------------

    def _iter_component_invocations(self, spec: ComponentSpec) -> list[tuple[Any, dict[str, Any]]]:
        """Return (artifact_key, params) pairs for one component spec."""
        if not spec.buckets:
            return [("__default__", self._component_params(spec, None))]
        return [
            (bucket.key, self._component_params(spec, bucket.params))
            for bucket in spec.buckets
        ]

    def _component_params(self, spec: ComponentSpec, bucket_params: dict[str, Any] | None) -> dict[str, Any]:
        """Merge exporter context, static spec params, and bucket params."""
        params = {
            "model_dir": self.model_dir,
            "model_name": self._component_model_name(spec),
            "output_dir": self._component_output_dir(spec),
            "int8": getattr(self, "int8", False),
            "quant_groups": getattr(self, "quant_groups", None),
        }
        params.update(spec.params)
        if bucket_params:
            params.update(bucket_params)
        return params

    def _component_model_name(self, spec: ComponentSpec) -> str:
        """Return the artifact name prefix passed to component exporters."""
        del spec
        return str(getattr(self, "model_type", self.model_name))

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        """Return the work directory for a component spec."""
        return os.path.join(self.work_dir, f"{self.model_name}-{spec.name}")

    def _record_component_artifact(self, spec: ComponentSpec, key: Any, onnx_path: str) -> None:
        """Record CPU ONNX paths for one artifact."""
        self.artifact_registry.record_onnx(spec.name, key, onnx_path)
        if spec.kind == "cpu_onnx":
            self.artifact_registry.record_cpu_onnx(onnx_path)

    @staticmethod
    def _call_export_fn(spec: ComponentSpec, params: dict[str, Any]) -> str | list[str] | CraftBundle:
        """Invoke the export function with the given params."""
        if spec.export_fn is None:
            raise ValueError(f"Component '{spec.name}' has no export_fn")
        return BaseComponentPipelineExporter._invoke_component_fn(spec.export_fn, params)

    @staticmethod
    def _invoke_component_fn(
        fn: Callable[..., str | list[str] | CraftBundle], params: dict[str, Any],
    ) -> str | list[str] | CraftBundle:
        """Call a component function, dropping injected params it does not accept."""
        signature = inspect.signature(fn)
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
            return fn(**params)
        accepted = {
            name
            for name, param in signature.parameters.items()
            if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        }
        return fn(**{key: value for key, value in params.items() if key in accepted})

    def _asset_source_path(self, asset: AssetSpec) -> str:
        """Resolve an asset's source file; relative names belong to the work directory."""
        src = asset.source_name
        return src if os.path.isabs(src) else os.path.join(self.work_dir, src)

    def _copy_component_asset(self, asset: AssetSpec) -> None:
        """Copy a single asset into the model output directory."""
        import shutil

        src = self._asset_source_path(asset)
        if not os.path.exists(src):
            if asset.required:
                raise FileNotFoundError(f"Required asset not found: {src}")
            progress.warning("Skip missing asset: %s", src)
            return
        dst = os.path.join(self.hmm_target_dir, asset.target_name)
        os.makedirs(os.path.dirname(dst) or self.hmm_target_dir, exist_ok=True)
        shutil.copy2(src, dst)
        progress.info("[assets] Copy asset: %s", asset.target_name)
