from __future__ import annotations

import signal
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from tiiny_export.core.display import PipelineDisplay, active_display, use_display
from tiiny_export.core.progress import ProgressPrinter, fmt_elapsed


progress = ProgressPrinter(__name__)


@contextmanager
def _sigterm_as_interrupt():
    """Convert SIGTERM on the main thread into KeyboardInterrupt so finally cancels child processes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_sigterm(signum, frame):
        del signum, frame
        raise KeyboardInterrupt("Received SIGTERM")

    previous = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@dataclass
class PipelineStage:
    name: str
    run_fn: Callable[[], None]
    enabled: bool = True


class PipelineRunner:
    def __init__(
        self,
        wait_fn: Callable[[str], None],
        setup_environment_fn: Optional[Callable[[], None]] = None,
        finalize_stage_fn: Optional[Callable[[str], None]] = None,
        finalize_pipeline_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self._wait_fn = wait_fn
        self._setup_environment_fn = setup_environment_fn
        self._finalize_stage_fn = finalize_stage_fn
        self._finalize_pipeline_fn = finalize_pipeline_fn

    def run(
        self,
        title: str,
        stages: Iterable[PipelineStage],
        post_steps: Optional[Iterable[Callable[[], None]]] = None,
        *,
        wait_for_tasks: bool = True,
        skip_postprocess: bool = False,
        display: Optional[PipelineDisplay] = None,
    ) -> None:
        pipeline_t0 = time.time()
        existing_display = active_display()
        active = display or existing_display or PipelineDisplay()
        display_ctx = nullcontext(active) if active is existing_display else use_display(active)

        with display_ctx, _sigterm_as_interrupt():
            progress.rule(f"Pipeline: {title}", log=f"[pipeline] Start: {title}")
            active.show_header(title)

            if self._setup_environment_fn is not None:
                self._setup_environment_fn()

            stage_list = list(stages)
            enabled_count = sum(1 for s in stage_list if s.enabled)

            succeeded = False
            try:
                phase_num = 0
                if stage_list:
                    phase_num += 1
                    active.show_phase_header(phase_num, "Prepare & Export")
                    stage_idx = 0
                    for stage in stage_list:
                        if not stage.enabled:
                            progress.info("[pipeline] Skip stage: %s", stage.name)
                            active.stage_skipped(stage.name)
                            continue

                        stage_idx += 1
                        progress.info("[pipeline] Running stage: %s", stage.name)
                        active.stage_start(stage_idx, enabled_count, stage.name)

                        t0 = time.time()
                        stage.run_fn()
                        elapsed = time.time() - t0

                        progress.info("[pipeline] Finished stage: %s (%.1fs)", stage.name, elapsed)
                        active.stage_finish(stage_idx, enabled_count, stage.name, elapsed)

                        if self._finalize_stage_fn is not None:
                            self._finalize_stage_fn(stage.name)

                if wait_for_tasks:
                    phase_num += 1
                    active.show_phase_header(phase_num, "Compile & Materialize")
                    progress.info("[pipeline] Waiting for compilation tasks")

                    t0 = time.time()
                    with active.compile_board():
                        self._wait_fn("Compilation tasks failed")
                    elapsed = time.time() - t0

                    progress.info("[pipeline] Compilation tasks finished (%.1fs)", elapsed)
                    active.show_compile_summary(elapsed)

                if skip_postprocess:
                    progress.info("[pipeline] Skip post-processing (--skip-postprocess)")
                    active.write_line("  [dim]⊘ Post-processing (skipped)[/dim]")
                elif post_steps is not None:
                    post_list = list(post_steps)
                    total_post = len(post_list)
                    if total_post:
                        phase_num += 1
                        active.show_phase_header(phase_num, "Package & Post-process")
                    for index, step in enumerate(post_list, start=1):
                        step_name = getattr(step, "__name__", f"step_{index}")

                        t0 = time.time()
                        step()
                        elapsed = time.time() - t0

                        progress.info("[pipeline] Finished post step #%d: %s (%.1fs)", index, step_name, elapsed)
                        active.post_step_done(index, total_post, step_name, elapsed)
                succeeded = True
            except KeyboardInterrupt as exc:
                active.show_interrupted(str(exc) or "Interrupted (Ctrl-C)")
                raise
            finally:
                try:
                    if self._finalize_pipeline_fn is not None:
                        self._finalize_pipeline_fn()
                except BaseException:
                    succeeded = False
                    raise
                finally:
                    total_elapsed = time.time() - pipeline_t0
                    status = "complete" if succeeded else "failed"
                    progress.rule(
                        f"Pipeline {status} ({fmt_elapsed(total_elapsed)})",
                        log=f"[pipeline] {status}: {title}",
                    )
