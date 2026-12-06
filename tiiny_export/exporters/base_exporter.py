from __future__ import annotations

import contextlib
import json
import os
import shutil
from abc import abstractmethod
from pathlib import Path
from typing import Callable, Optional

from tiiny_export.core.pipeline import PipelineRunner, PipelineStage
from tiiny_export.core.postprocess import copy_embedding_files, copy_tokenizer_files
from tiiny_export.core.progress import ProgressPrinter
from tiiny_export.core.resources import cleanup_memory


progress = ProgressPrinter(__name__)


class BaseExporter:
    """Common initialisation and utilities shared by all top-level exporters."""

    backend = "craft"

    def __init__(
        self,
        *,
        model_dir: str,
        project_root: str,
        work_dir: str,
        output_dir: str,
    ) -> None:
        self.project_root = os.path.abspath(project_root)
        self.work_dir = work_dir
        self.output_dir = output_dir

        self.model_dir = model_dir
        self.model_name = Path(self.model_dir).name
        self.output_name = self._validate_output_name(self.model_name)
        self._reset_output_paths()

        self.max_concurrent: int = 0

    @staticmethod
    def _validate_output_name(output_name: str) -> str:
        """Validate a package directory name under the configured output dir."""
        if not output_name or not output_name.strip():
            raise ValueError("Output name must be a non-empty directory name")
        clean_name = output_name.strip()
        if clean_name in {".", ".."}:
            raise ValueError(f"Invalid output name: {output_name!r}")
        if os.path.basename(clean_name) != clean_name or os.path.isabs(clean_name):
            raise ValueError(f"Output name must be a directory name, not a path: {output_name!r}")
        return clean_name

    def _reset_output_paths(self) -> None:
        self.hmm_target_dir = os.path.join(self.project_root, self.output_dir, self.output_name)
        self.build_dir = Path(self.project_root, self.work_dir, self.output_name).resolve()
        self.log_dir = str(self.build_dir / "logs")

    def _ensure_output_dirs(self) -> None:
        os.makedirs(self.hmm_target_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def set_output_name(self, output_name: str) -> None:
        """Override the runtime package directory name without changing artifact names."""
        self.output_name = self._validate_output_name(output_name)
        self._reset_output_paths()

    # -- shared pipeline callbacks ------------------------------------------

    def _wait_all_tasks(self, error_message: str) -> None:
        """Wait for any asynchronous compilation tasks (overridden by subclasses)."""
        del error_message

    def _finalize_stage(self, stage_name: str) -> None:
        """Release runtime memory after each pipeline stage."""
        del stage_name
        cleanup_memory()

    def _finalize_pipeline(self) -> None:
        """Release runtime memory after the full pipeline finishes."""
        cleanup_memory()

    # -- shared helpers -----------------------------------------------------

    @staticmethod
    def _sanitize_log_token(token: str) -> str:
        """Make user-facing stage names safe for log filenames."""
        return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in token).strip("_") or "task"

    @staticmethod
    def _get_current_time() -> str:
        """Return the current local timestamp used in progress output."""
        from datetime import datetime

        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _write_json_config(
        self,
        config_json: dict,
        filename: str = "config.json",
        ensure_ascii: bool = True,
    ) -> None:
        """Write exporter metadata JSON into the model output directory."""
        config_path = os.path.join(self.hmm_target_dir, filename)
        print("Config JSON:", json.dumps(config_json, indent=4, ensure_ascii=ensure_ascii))
        print("Writing config.json to %s" % config_path)
        from tiiny_export.core.io import write_json

        write_json(config_path, config_json, indent=4, ensure_ascii=ensure_ascii)

    @staticmethod
    def _as_onnx_files(result: str | list[str] | tuple[str, ...]) -> list[str]:
        """Normalize exporter return values to a list of ONNX paths."""
        if isinstance(result, str):
            return [result]
        return list(result)

    def _copy_onnx_files_to_target(self, source_dir: str, expected_files: list[str] | None = None) -> None:
        """Copy CPU-side ONNX artifacts into the model output directory."""
        if expected_files is None:
            candidates = [os.path.join(source_dir, f) for f in os.listdir(source_dir) if f.endswith(".onnx")]
        else:
            candidates = expected_files
        for src_path in candidates:
            if not os.path.exists(src_path):
                progress.warning("Skip missing ONNX file: %s", src_path)
                continue
            shutil.copy2(src_path, os.path.join(self.hmm_target_dir, os.path.basename(src_path)))
            self._copy_onnx_external_data_to_target(src_path)

    def _copy_onnx_external_data_to_target(self, onnx_path: str) -> None:
        """Copy external tensor data files referenced by an ONNX model, if any."""
        try:
            import onnx
            from onnx.external_data_helper import uses_external_data
        except Exception as exc:
            progress.warning("Skip ONNX external data scan because onnx is unavailable: %s", exc)
            return

        try:
            model = onnx.load(onnx_path, load_external_data=False)
        except Exception as exc:
            progress.warning("Skip ONNX external data scan for %s: %s", onnx_path, exc)
            return

        model_dir = os.path.dirname(onnx_path)
        copied: set[str] = set()
        for tensor in model.graph.initializer:
            if not uses_external_data(tensor):
                continue
            location = next((entry.value for entry in tensor.external_data if entry.key == "location"), None)
            if not location or location in copied:
                continue
            src_path = location if os.path.isabs(location) else os.path.join(model_dir, location)
            if not os.path.exists(src_path):
                progress.warning("Skip missing ONNX external data file: %s", src_path)
                continue
            target_location = os.path.basename(location) if os.path.isabs(location) else os.path.normpath(location)
            if target_location.startswith(".."):
                target_location = os.path.basename(location)
            dst_path = os.path.join(self.hmm_target_dir, target_location)
            os.makedirs(os.path.dirname(dst_path) or self.hmm_target_dir, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            copied.add(location)

    @staticmethod
    def _parse_size(size: str) -> tuple[int, int]:
        """Parse WIDTH:HEIGHT strings used by image and VLM configs."""
        width, height = size.split(":")
        return int(width), int(height)

    def _copy_workdir_embeddings(self, component_dir_name: str, embeddings: dict[str, str]) -> None:
        """Copy embedding files from a work-dir component into the output dir."""
        src_dir = os.path.join(self.work_dir, component_dir_name)
        copy_embedding_files(
            {os.path.join(src_dir, emb_file): emb_name for emb_file, emb_name in embeddings.items()},
            self.hmm_target_dir,
        )

    def _copy_model_tokenizer(self, target_name: str | None = None) -> None:
        """Copy tokenizer assets from the source model into the output dir."""
        copy_tokenizer_files(self.model_dir, os.path.join(self.hmm_target_dir, target_name or self.model_name))

    @contextlib.contextmanager
    def _phase_log_context(self, phase: str, task_name: str):
        from tiiny_export.core.diagnostics import run_context

        with run_context(
            self.build_dir,
            {"model_dir": self.model_dir},
            max_concurrent=self.max_concurrent,
        ) as run:
            with run.phase(phase, task_name):
                yield

    # -- pipeline execution -------------------------------------------------

    @abstractmethod
    def _build_stages(self) -> list[PipelineStage]: ...

    @abstractmethod
    def _build_post_steps(self) -> list[Callable[[], None]]: ...

    @abstractmethod
    def _pipeline_title(self) -> str: ...

    def run_export_pipeline(
        self,
        *,
        skip_postprocess: bool = False,
        skip_stages: Optional[set[str]] = None,
        include_stages: Optional[set[str]] = None,
        package_only: bool = False,
    ) -> None:
        """Run export stages, compilation wait, postprocess, and cleanup hooks."""
        self._ensure_output_dirs()

        stages = self._build_stages()
        known = {s.name for s in stages}

        if include_stages and skip_stages:
            raise ValueError("include_stages and skip_stages are mutually exclusive")

        if include_stages:
            unknown = include_stages - known
            if unknown:
                raise ValueError(
                    f"Unknown stage(s): {', '.join(sorted(unknown))}. Available: {', '.join(sorted(known))}"
                )
            for stage in stages:
                stage.enabled = stage.name in include_stages

        if skip_stages:
            unknown = skip_stages - known
            if unknown:
                raise ValueError(
                    f"Unknown stage(s): {', '.join(sorted(unknown))}. Available: {', '.join(sorted(known))}"
                )
            for stage in stages:
                if stage.name in skip_stages:
                    stage.enabled = False

        if package_only:
            stages = []

        wrapped_stages: list[PipelineStage] = []
        for stage in stages:
            wrapped_stages.append(
                PipelineStage(
                    name=stage.name,
                    enabled=stage.enabled,
                    run_fn=self._wrap_export_stage(stage.name, stage.run_fn),
                )
            )

        post_steps = [
            self._wrap_post_step(index, step) for index, step in enumerate(self._build_post_steps(), start=1)
        ]

        runner = PipelineRunner(
            wait_fn=self._wait_all_tasks,
            setup_environment_fn=None,
            finalize_stage_fn=self._finalize_stage,
            finalize_pipeline_fn=self._finalize_pipeline,
        )
        from tiiny_export.core.diagnostics import run_context
        from tiiny_export.core.display import PipelineDisplay, active_display, use_display

        with run_context(
            self.build_dir,
            {
                "model_dir": self.model_dir,
                "model_name": self.model_name,
                "backend": "craft",
                "package_only": package_only,
                "output_directory": self.hmm_target_dir,
            },
            max_concurrent=self.max_concurrent,
        ) as run:
            display = active_display() or PipelineDisplay(
                backend="craft",
                max_concurrent=self.max_concurrent,
                output_dir=self.hmm_target_dir,
                run_dir=str(run.root / "latest"),
            )
            with use_display(display):
                runner.run(
                    title=self._pipeline_title(),
                    stages=wrapped_stages,
                    post_steps=post_steps,
                    wait_for_tasks=not package_only,
                    skip_postprocess=skip_postprocess,
                    display=display,
                )

    def _wrap_export_stage(self, stage_name: str, run_fn: Callable[[], None]) -> Callable[[], None]:
        """Wrap an export stage with phase logging."""

        def _wrapped() -> None:
            with self._phase_log_context("export", stage_name):
                progress.info("[export] Stage start: %s", stage_name)
                try:
                    run_fn()
                except Exception:
                    from tiiny_export.core.display import active_display

                    log_path = os.path.join(self.log_dir, f"export_{stage_name}.log")
                    display = active_display()
                    if display is not None:
                        display.stage_failed(stage_name, log_path=log_path)
                    else:
                        progress.print(
                            f"  [bold red]Export stage failed: {stage_name}[/bold red]. "
                            f"See {log_path}. "
                            "Cleaning up pipeline resources and submitted compilation tasks.",
                            log=f"[export] Stage failed: {stage_name}; cleaning up submitted compilation tasks",
                        )
                    raise
                progress.info("[export] Stage end: %s", stage_name)

        return _wrapped

    def _wrap_post_step(self, step_index: int, step_fn: Callable[[], None]) -> Callable[[], None]:
        """Wrap a postprocess step with phase logging and a stable name."""
        step_name = getattr(step_fn, "__name__", f"post_step_{step_index}")

        def _wrapped() -> None:
            with self._phase_log_context("postprocess", step_name):
                progress.info("[postprocess] Step start: %s", step_name)
                step_fn()
                progress.info("[postprocess] Step end: %s", step_name)

        _wrapped.__name__ = step_name
        return _wrapped
