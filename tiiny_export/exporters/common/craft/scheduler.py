"""Affinity-aware Craft compilation scheduling and async group materialization.

Avoids two sources of wasted concurrency in Craft compilation:
1. Barrier serialization across CraftBuildGroups.
2. Lock-waiting starvation when multiple concurrent workers compile graphs that share
   the same cold SDK block cache keys (serialized by ``fcntl.flock`` inside ``tiiny_ir``).

All imports of compiler SDK modules remain lazy so package-only workflows stay SDK-free.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import marshal
import os
import pickle
import signal
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from tiiny_export.core.diagnostics import current_run, phase
from tiiny_export.core.display import active_display
from tiiny_export.core.io import write_json
from tiiny_export.core.tasks import start_task, stop_tasks


if TYPE_CHECKING:
    from tiiny_export.exporters.common.craft.pipeline import CraftGraphSpec


def compute_worker_jobs(default_jobs: int, worker_budget: int, *, cpu_count: int | None = None) -> int:
    """Scale per-worker compiler threads so concurrent workers do not oversubscribe CPU cores.

    ``tiiny_ir.BuildOptions.cache_dict()`` excludes ``jobs``, so reducing ``jobs`` under
    multi-worker concurrency never invalidates SDK block or schedule caches.
    """
    cores = available_cpu_count() if cpu_count is None else cpu_count
    if not cores or cores <= 0:
        return max(1, int(default_jobs))
    return max(1, min(int(default_jobs), cores // max(1, worker_budget)))


def available_cpu_count() -> int:
    """Respect CPU affinity when running under a container or taskset."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _configuration(value: Any, seen: frozenset[int] = frozenset()) -> Any:
    """Describe declarations without tracing a graph or reading checkpoint payloads.

    This is an affinity hint, never an SDK cache identity. Unknown/cyclic objects
    can collide, so hints must not prevent dispatch once all tasks are queued.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if id(value) in seen:
        return ["cycle", _block_qualname(type(value))]
    seen = seen | {id(value)}
    if isinstance(value, (type, ModuleType)):
        return _block_qualname(value)
    if isinstance(value, Mapping):
        return {str(k): _configuration(v, seen) for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (tuple, list)):
        return [_configuration(v, seen) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_configuration(v, seen) for v in value), key=repr)
    if inspect.ismethod(value):
        return [_configuration(value.__func__, seen), _configuration(value.__self__, seen)]
    if inspect.isfunction(value):
        fn = inspect.unwrap(value)
        return {
            "function": _block_qualname(value),
            "code": hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest(),
            "defaults": _configuration((fn.__defaults__, fn.__kwdefaults__), seen),
            "closure": [_configuration(cell.cell_contents, seen) for cell in fn.__closure__ or ()],
            # Model.as_block generates its explicit ABI using these globals.
            "forward": _configuration(fn.__globals__.get("__craft_forward"), seen),
        }
    if hasattr(value, "tobytes") and hasattr(value, "dtype") and hasattr(value, "shape"):
        return [str(value.dtype), tuple(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    if hasattr(value, "__dict__"):
        return [
            _block_qualname(type(value)),
            {k: _configuration(v, seen) for k, v in sorted(vars(value).items())
             if not k.startswith("_") or k == "_parameter_layouts"},
        ]
    return str(value)


def _block_qualname(block: Any) -> str:
    if block is None:
        return "None"
    module = getattr(block, "__module__", None)
    qualname = getattr(block, "__qualname__", None) or type(block).__name__
    return f"{module}.{qualname}" if module else str(qualname)


def _stage_constant_signature(stage: Any) -> tuple[Any, ...]:
    constants = getattr(stage, "constants", None)
    if constants is None or not getattr(constants, "rows", None):
        return ()
    row0 = constants.rows[0]
    items: list[tuple[Any, ...]] = []
    for binding in row0:
        spec = getattr(binding, "spec", None)
        shape = tuple(spec.shape) if spec is not None else ()
        dtype = str(spec.dtype) if spec is not None else ""
        recipe = getattr(binding, "recipe", None)
        transform = getattr(recipe, "transform", None)
        # Derived constants (e.g., bucket-specific static RoPE tables) affect block cache keys,
        # whereas per-layer checkpoint weight names (blocks.0.* vs blocks.10.*) do not.
        key = getattr(binding, "key", None) if transform == "derived_constant" else None
        items.append((shape, dtype, transform, key))
    return tuple(items)


def _walk_flow_calls(nodes: Iterable[Any]) -> Iterable[Any]:
    for node in nodes:
        if hasattr(node, "stage") and hasattr(node, "inputs"):
            yield node
        for attr in ("calls", "body", "then_calls", "else_calls"):
            children = getattr(node, attr, None)
            if children:
                yield from _walk_flow_calls(children)


def _dataflow_stage_io_shapes(program: Any) -> dict[int, tuple[tuple[tuple[int, ...], ...], ...]]:
    dataflow = getattr(program, "dataflow", None)
    if dataflow is None:
        return {}
    shapes: dict[str, tuple[int, ...]] = {}
    for port in getattr(dataflow, "arguments", ()) or ():
        spec = getattr(port, "spec", None)
        if spec is not None:
            shapes[str(port.name)] = tuple(spec.shape)
    for buf in getattr(dataflow, "buffers", ()) or ():
        spec = getattr(buf, "spec", None)
        if spec is not None:
            shapes[str(buf.name)] = tuple(spec.shape)
    for view in getattr(dataflow, "views", ()) or ():
        tensor = view.tensor
        shapes[str(tensor.name)] = tuple(tensor.spec.shape)

    by_stage: dict[int, list[tuple[tuple[int, ...], ...]]] = {}
    for call in _walk_flow_calls(getattr(dataflow, "body", ()) or ()):
        stage_idx = int(call.stage)
        call_shapes = tuple(shapes.get(str(name), ()) for name in (call.inputs or ()))
        if call_shapes:
            by_stage.setdefault(stage_idx, []).append(call_shapes)
    return {idx: tuple(sorted(set(entries))) for idx, entries in by_stage.items()}


def _dataflow_stage_storage(program: Any) -> dict[int, Any]:
    dataflow = getattr(program, "dataflow", None)
    if dataflow is None:
        return {}
    views = {
        view.tensor.name: (view.tensor.spec, view.source.spec, view.axis, view.native)
        for view in getattr(dataflow, "views", ())
    }
    result: dict[int, list[Any]] = {}
    for call in _walk_flow_calls(getattr(dataflow, "body", ())):
        storage = (
            tuple(views.get(name) for name in (*call.inputs, *getattr(call, "outputs", ()))),
            getattr(call, "input_layout", None), getattr(call, "output_layout", None),
        )
        result.setdefault(int(call.stage), []).append(_configuration(storage))
    return result


def _compile_options_signature(options: Any) -> Any:
    cache_dict = getattr(options, "cache_dict", None)
    if callable(cache_dict):
        return cache_dict()
    raw = vars(options) if hasattr(options, "__dict__") else repr(options)
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if k != "jobs"}
    return raw


def graph_block_signatures(spec: CraftGraphSpec) -> frozenset[str]:
    """Return cheap affinity hints; SDK keys additionally depend on lowered physical IR."""
    program = spec.program
    opts_sig = _compile_options_signature(spec.compile_options)
    following = tuple(getattr(program, "following", ()) or ())
    stage_io = _dataflow_stage_io_shapes(program)
    stage_storage = _dataflow_stage_storage(program)
    sigs: set[str] = set()

    if following:
        for index, stage in enumerate(following):
            payload = {
                "block": _configuration(getattr(stage, "block", None)),
                "codegen": getattr(stage, "codegen_backend", None),
                "native_io": bool(getattr(stage, "native_io", False)),
                "consts": _stage_constant_signature(stage),
                "io": stage_io.get(index, ()),
                "storage": stage_storage.get(index, ()),
                "opts": opts_sig,
            }
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
            sigs.add(digest)
    else:
        first_input = getattr(program, "first_input", None)
        data_inputs = tuple(getattr(program, "data_inputs", ()) or ())
        payload = {
            "block": _configuration(getattr(program, "block", None)),
            "block_shape": getattr(program, "block_shape", None),
            "first_input": tuple(first_input.shape) if first_input is not None else None,
            "data_inputs": tuple(tuple(item.shape) for item in data_inputs if hasattr(item, "shape")),
            "consts": _stage_constant_signature(program),
            "opts": opts_sig,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
        sigs.add(digest)

    return frozenset(sigs)


def select_next_craft_task(
    pending_indices: Sequence[int],
    *,
    block_sigs: Mapping[int, frozenset[str]],
    compiling_blocks: set[str],
    warmed_blocks: set[str],
    has_active: bool,
    defer_followers: bool = True,
) -> int | None:
    """Choose the best next Craft task index to minimize ``blocks/<key>.lock`` contention.

    Policy:
    1. Prefer any task with zero overlap against ``compiling_blocks`` (zero lock wait;
       already-warmed tasks run immediately in seconds, independent cold leaders run
       in full parallel).
    2. If every pending task overlaps with ``compiling_blocks``:
       - Defer tasks whose entire cold block set is already being compiled by an active
         worker (exact followers such as ``dit_part2`` waiting on ``dit``), because
         launching them now would only block a worker slot on ``fcntl.flock``.
       - If a task still introduces novel cold blocks not covered by ``compiling_blocks``
         or ``warmed_blocks``, dispatch the one with the fewest conflicts so free worker
         slots stay productive.
    3. If ``has_active`` is False, always pick the first pending task (guarantees progress).
       When ``defer_followers`` is False, use spare slots even for suspected followers:
       structural hints cannot prove that the SDK cache keys actually coincide.
    """
    if not pending_indices:
        return None
    if not has_active or not compiling_blocks:
        return pending_indices[0]

    # Fast path: zero conflict with currently compiling blocks.
    best_zero: tuple[int, int, int] | None = None
    for order, index in enumerate(pending_indices):
        sigs = block_sigs.get(index, frozenset())
        cold = sigs - warmed_blocks
        if not (cold & compiling_blocks):
            # Prefer already-warmed tasks (0 cold blocks) first to finish groups quickly,
            # otherwise preserve declaration order.
            score = (0 if not cold else 1, order, index)
            if best_zero is None or score < best_zero:
                best_zero = score
    if best_zero is not None:
        return best_zero[2]

    # Partial overlap: only dispatch a task that introduces at least one novel cold block.
    best_partial: tuple[int, int, int, int] | None = None
    for order, index in enumerate(pending_indices):
        sigs = block_sigs.get(index, frozenset())
        cold = sigs - warmed_blocks
        novel = cold - compiling_blocks
        if not novel:
            continue
        conflicts = len(cold & compiling_blocks)
        score = (conflicts, -len(novel), order, index)
        if best_partial is None or score < best_partial:
            best_partial = score
    if best_partial is not None:
        return best_partial[3]
    return None if defer_followers else pending_indices[0]


class CraftWarmCacheHints:
    """Remember successful graph observations, validating their SDK artifacts on reuse.

    Records only influence scheduling. The SDK still computes its own keys and
    validates/locks the cache before using any compilation result.
    """

    def __init__(self, cache_dir: Path, fingerprint: Mapping[str, Any]) -> None:
        self.sdk = Path(cache_dir) / "sdk" / "blocks"
        epoch = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        self.directory = Path(cache_dir) / "scheduling" / epoch

    def _path(self, signatures: frozenset[str]) -> Path:
        key = hashlib.sha256(json.dumps(sorted(signatures)).encode()).hexdigest()
        return self.directory / f"{key}.json"

    def is_warm(self, signatures: frozenset[str]) -> bool:
        try:
            keys = json.loads(self._path(signatures).read_text())["blocks"]
            if not keys:
                return False
            for key in keys:
                record = json.loads((self.sdk / f"{key}.json").read_text())
                root = self.sdk / record["dir"]
                if not record["files"] or not all(
                    (root / name).is_file() and (root / name).stat().st_size == record["sizes"][name]
                    for name in record["files"]
                ):
                    return False
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def record(self, signatures: frozenset[str], compiled: Any) -> None:
        report = getattr(compiled, "report", None)
        blocks = getattr(report, "blocks", ())
        if blocks:
            write_json(self._path(signatures), {"blocks": sorted({block.cache_key for block in blocks})})


def _format_size(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _compiled_detail(compiled: Any) -> str | None:
    report = getattr(compiled, "report", None)
    blocks = getattr(report, "blocks", ()) if report is not None else ()
    if not blocks:
        return None
    hits = sum(1 for block in blocks if getattr(block, "cache_hit", False))
    return f"{hits}/{len(blocks)} blocks cached"


def _bundle_detail(bundle: Any) -> str | None:
    components = getattr(bundle, "components", None)
    packages = getattr(bundle, "weight_packages", None)
    directory = getattr(bundle, "directory", None)
    if not isinstance(components, Mapping):
        return None
    hmms = sum(len(getattr(comp, "graphs", ())) for comp in components.values())
    total_bytes = 0
    if isinstance(packages, Mapping) and directory:
        root = Path(directory)
        for pkg in packages.values():
            data = getattr(pkg, "data", None)
            if data:
                path = root / data
                try:
                    total_bytes += path.stat().st_size
                except OSError:
                    pass
    parts: list[str] = []
    if hmms:
        parts.append(f"{hmms} hmm" if hmms == 1 else f"{hmms} hmms")
    if total_bytes > 0:
        parts.append(_format_size(total_bytes))
    return " · ".join(parts) if parts else None


def _import_callable(qualname: str) -> Callable[..., Any]:
    import importlib

    module, name = qualname.split(":", 1)
    return getattr(importlib.import_module(module), name)


def run_craft_tasks(
    worker: str,
    tasks: list[dict[str, Any]],
    *,
    max_concurrent: int,
    block_sigs_by_name: Mapping[str, frozenset[str]] | None = None,
    warm_hints: CraftWarmCacheHints | None = None,
) -> list[Any]:
    """Execute Craft compile tasks with affinity-aware leader-first worker scheduling."""
    if type(max_concurrent) is not int or max_concurrent < 0:
        raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")
    effective_limit = max(1, len(tasks)) if max_concurrent == 0 else max_concurrent
    if len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError("compile task names must be unique")
    if effective_limit == 1 or len(tasks) < 2:
        function = _import_callable(worker)
        results: list[Any] = []
        for task in tasks:
            with phase("compile", task["name"], artifact_directory=task.get("artifact_directory")):
                results.append(function(**task["kwargs"]))
        return results

    diagnostics = current_run()
    if diagnostics is None:
        raise RuntimeError("parallel tasks require an active run context")
    requests_root = diagnostics.directory / "tasks"
    requests_root.mkdir(exist_ok=True)
    requests = requests_root / str(time.time_ns())
    requests.mkdir()

    sigs_by_index = {
        index: (block_sigs_by_name.get(task["name"], frozenset()) if block_sigs_by_name else frozenset())
        for index, task in enumerate(tasks)
    }
    results = [None] * len(tasks)
    pending = list(range(len(tasks)))
    active: dict[Any, tuple[int, dict[str, Any], Path, float, frozenset[str]]] = {}
    warmed_blocks: set[str] = set()
    if warm_hints is not None:
        for sigs in sigs_by_index.values():
            if warm_hints.is_warm(sigs):
                warmed_blocks.update(sigs)

    def _compiling_blocks() -> set[str]:
        blocks: set[str] = set()
        for _, _, _, _, sigs in active.values():
            blocks.update(sigs - warmed_blocks)
        return blocks

    try:
        while pending or active:
            while pending and len(active) < effective_limit:
                next_idx = select_next_craft_task(
                    pending,
                    block_sigs=sigs_by_index,
                    compiling_blocks=_compiling_blocks(),
                    warmed_blocks=warmed_blocks,
                    has_active=bool(active),
                    defer_followers=False,
                )
                if next_idx is None:
                    break
                pending.remove(next_idx)
                task = tasks[next_idx]
                record = diagnostics.start_phase(
                    "compile",
                    task["name"],
                    artifact_directory=task.get("artifact_directory"),
                )
                request_path = requests / f"{next_idx:03d}_{task['name']}.json"
                output_path = request_path.with_suffix(".pickle")
                log_path = diagnostics.directory / record["log"]
                process = start_task(worker, task["kwargs"], log=log_path, requests=requests, result=output_path)
                record["pid"] = process.pid
                diagnostics.save()
                active[process] = (next_idx, record, output_path, time.monotonic(), sigs_by_index[next_idx])

            for process, (index, record, output_path, started, sigs) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                error: BaseException | None = None
                try:
                    if code:
                        raise RuntimeError(
                            f"{tasks[index]['name']} compile worker exited with {code}; "
                            f"see {diagnostics.directory / record['log']}"
                        )
                    # Produced by our own local compiler worker.
                    with output_path.open("rb") as stream:
                        results[index] = pickle.load(stream)
                    warmed_blocks.update(sigs)
                    if warm_hints is not None:
                        warm_hints.record(sigs, results[index])
                except BaseException as failure:
                    error = failure
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise
                finally:
                    diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=error)
                    del active[process]
            if active:
                time.sleep(0.05)
    except BaseException as failure:
        stop_tasks(list(active))
        for _, (_, record, _, started, _) in active.items():
            diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=failure)
            record["status"] = "cancelled"
        diagnostics.save()
        raise
    return results


@dataclass
class _PendingCraftGraph:
    task_id: int
    group_job: _CraftGroupJob
    spec_index: int
    spec: CraftGraphSpec
    block_sigs: frozenset[str]
    worker_kwargs: dict[str, Any]
    artifact_directory: str
    warm_hints: CraftWarmCacheHints


@dataclass
class _CraftGroupJob:
    group_id: int
    group_name: str
    pipeline: Any
    specs: tuple[CraftGraphSpec, ...]
    resolvers: dict[str, Any]
    cache_dir: Path
    ir_root: Path
    output_dir: Path
    emit_ir: str
    bundle_kwargs: dict[str, Any]
    on_complete: Callable[[Any], None]
    on_error: Callable[[BaseException], None]
    compiled: list[Any] = field(default_factory=list)
    remaining: int = 0
    published: bool = False
    failed: bool = False

    def __post_init__(self) -> None:
        self.compiled = [None] * len(self.specs)
        self.remaining = len(self.specs)


class CraftAsyncScheduler:
    """Coordinate cross-group Craft compilation.

    Shares one ``--max-concurrent`` budget across workers, applies affinity-aware
    leader-first dispatch across all pending CraftBuildGroups, and
    materializes/publishes each CraftBuildGroup atomically as soon as its graphs finish.

    By default (``fail_fast=False``), a single graph or group failure is reported
    immediately while other independent tasks keep running to completion; explicit
    interruption (``KeyboardInterrupt`` / ``SIGTERM``) always cancels all workers.
    """

    def __init__(
        self,
        exporter: Any,
        *,
        max_concurrent: int,
        fail_fast: bool = False,
        max_materialize: int | None = None,
    ) -> None:
        if type(max_concurrent) is not int or max_concurrent < 0:
            raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")
        self._exporter = exporter
        self._max_concurrent = max_concurrent
        self._fail_fast = fail_fast
        if max_materialize is None:
            env_mat = os.environ.get("TIINY_CRAFT_MAX_MATERIALIZE", "").strip()
            if env_mat:
                max_materialize = max(1, int(env_mat))
            else:
                max_materialize = 4 if max_concurrent == 0 else min(4, max_concurrent)
        if type(max_materialize) is not int or max_materialize < 1:
            raise ValueError("max_materialize must be a positive integer")
        self._max_materialize = max_materialize
        self._groups: list[_CraftGroupJob] = []
        self._pending: list[_PendingCraftGraph] = []
        self._active: dict[Any, tuple[_PendingCraftGraph, dict[str, Any], Path, float]] = {}
        self._warmed_blocks: set[str] = set()
        self._next_task_id = 0
        self._requests_dir: Path | None = None
        self._materializing: dict[Any, tuple[_CraftGroupJob, dict[str, Any], Path, float]] = {}
        self._cancelled = False
        self._errors: list[BaseException] = []
        # Reserve against a finite configured capacity, including groups enqueued later.
        # Unlimited mode retains default jobs rather than serializing each compiler internally.
        self._worker_budget = max_concurrent or 1

    def worker_jobs(self, default_jobs: int) -> int:
        return compute_worker_jobs(default_jobs, self._worker_budget)

    @property
    def active_count(self) -> int:
        return len(self._active) + len(self._materializing)

    def has_work(self) -> bool:
        return not self._cancelled and bool(
            self._pending
            or self._active
            or self._materializing
            or any(not g.published and not g.failed for g in self._groups)
        )

    def _raise_collected_errors(self) -> None:
        if not self._errors:
            return
        errors, self._errors = self._errors, []
        if len(errors) == 1:
            raise errors[0]
        summary = "; ".join(str(err) for err in errors)
        raise RuntimeError(f"{len(errors)} Craft tasks failed: {summary}")

    def _available_slots(self) -> int:
        if self._max_concurrent == 0:
            return len(self._pending) + 1
        return max(0, self._max_concurrent - self.active_count)

    def _compiling_blocks(self) -> set[str]:
        blocks: set[str] = set()
        for item, _, _, _ in self._active.values():
            blocks.update(item.block_sigs - self._warmed_blocks)
        return blocks

    def _ensure_requests_dir(self) -> Path:
        if self._requests_dir is None:
            diagnostics = current_run()
            if diagnostics is None:
                raise RuntimeError("parallel Craft scheduling requires an active run context")
            root = diagnostics.directory / "tasks"
            root.mkdir(exist_ok=True)
            self._requests_dir = root / f"craft_{time.time_ns()}"
            self._requests_dir.mkdir()
        return self._requests_dir

    def enqueue_group(
        self,
        *,
        group_name: str,
        pipeline: Any,
        specs: tuple[CraftGraphSpec, ...],
        resolvers: dict[str, Any],
        cache_dir: Path,
        ir_root: Path,
        output_dir: Path,
        emit_ir: str,
        bundle_kwargs: dict[str, Any],
        on_complete: Callable[[Any], None],
        on_error: Callable[[BaseException], None],
        cache_fingerprint: Mapping[str, Any],
    ) -> None:
        group_id = len(self._groups)
        job = _CraftGroupJob(
            group_id=group_id,
            group_name=group_name,
            pipeline=pipeline,
            specs=specs,
            resolvers=resolvers,
            cache_dir=cache_dir,
            ir_root=ir_root,
            output_dir=output_dir,
            emit_ir=emit_ir,
            bundle_kwargs=bundle_kwargs,
            on_complete=on_complete,
            on_error=on_error,
        )
        self._groups.append(job)
        cls = type(pipeline)
        qualname = f"{cls.__module__}:{cls.__qualname__}"
        init_kwargs = pipeline.worker_kwargs()
        warm_hints = CraftWarmCacheHints(cache_dir, cache_fingerprint)
        display = active_display()
        for index, spec in enumerate(specs):
            block_sigs = graph_block_signatures(spec)
            is_warm = warm_hints.is_warm(block_sigs)
            if is_warm:
                self._warmed_blocks.update(block_sigs)
            self._next_task_id += 1
            self._pending.append(
                _PendingCraftGraph(
                    task_id=self._next_task_id,
                    group_job=job,
                    spec_index=index,
                    spec=spec,
                    block_sigs=block_sigs,
                    worker_kwargs={
                        "pipeline_class": qualname,
                        "pipeline_kwargs": init_kwargs,
                        "graph_name": spec.name,
                        "cache_dir": str(cache_dir),
                        "debug_dir": str(ir_root),
                        "emit_ir": emit_ir,
                    },
                    artifact_directory=str(ir_root / spec.name),
                    warm_hints=warm_hints,
                )
            )
            if display is not None:
                display.register_task(
                    f"craft:{self._next_task_id}",
                    spec.name,
                    kind="craft",
                    group=group_name,
                    detail="warm cache" if is_warm else None,
                )
        if display is not None:
            unit = "graph" if len(specs) == 1 else "graphs"
            display.register_task(
                f"pack:{group_name}:{group_id}",
                group_name,
                kind="pack",
                group=group_name,
                detail=f"{len(specs)} {unit}",
            )
        # Immediately start eligible workers when parallel mode is active so Craft
        # compiles overlap with subsequent ONNX exports or group setup.
        if self._max_concurrent != 1:
            self.pump()

    def _finish_group(self, job: _CraftGroupJob) -> None:
        if job.published:
            return
        run = current_run()
        display = active_display()
        pack_id = f"pack:{job.group_name}:{job.group_id}"
        started = time.monotonic()
        if display is not None:
            display.start_task(pack_id, label=job.group_name, kind="pack", group=job.group_name)
        previous_directory = run.component_directory if run is not None else None
        if run is not None:
            run.component_directory = job.output_dir.parent
        error: BaseException | None = None
        bundle: Any = None
        try:
            bundle = job.pipeline.materialize_bundle(
                specs=job.specs,
                compiled=tuple(job.compiled),
                resolvers=job.resolvers,
                output_dir=job.output_dir,
                **job.bundle_kwargs,
            )
            job.on_complete(bundle)
            job.published = True
        except BaseException as exc:
            error = exc
            job.on_error(exc)
            raise
        finally:
            if display is not None:
                display.finish_task(
                    pack_id,
                    ok=(error is None),
                    error=(str(error) if error is not None else None),
                    elapsed=time.monotonic() - started,
                    detail=_bundle_detail(bundle) if error is None else None,
                )
            if run is not None:
                run.component_directory = previous_directory

    def _run_serial_item(self, item: _PendingCraftGraph) -> None:
        from tiiny_export.exporters.common.craft.pipeline import CraftCacheLayout, _prepare_graph_spec
        from tiiny_export.exporters.common.craft.weights import CraftCompileSamples

        job = item.group_job
        cache = CraftCacheLayout.from_dir(job.cache_dir)
        resolver = job.resolvers[item.spec.weight_group]
        namespace = job.pipeline.cache_namespace(item.spec.weight_group)
        samples = CraftCompileSamples(resolver, cache.compile_samples(namespace))
        graph_dir = Path(item.artifact_directory)
        display = active_display()
        task_key = f"craft:{item.task_id}"
        started = time.monotonic()
        if display is not None:
            display.start_task(task_key, label=item.spec.name, kind="craft", group=job.group_name)
        error: BaseException | None = None
        compiled: Any = None
        try:
            with phase("compile", item.spec.name, artifact_directory=graph_dir):
                compiled = _prepare_graph_spec(
                    item.spec,
                    resolver=resolver,
                    samples=samples,
                    sdk_cache_dir=cache.sdk,
                    graph_debug_dir=graph_dir,
                    emit_ir=job.emit_ir,
                    transform_compiled=job.pipeline.transform_compiled_graph,
                )
        except BaseException as exc:
            error = exc
            raise
        finally:
            if display is not None:
                display.finish_task(
                    task_key,
                    ok=(error is None),
                    error=(str(error) if error is not None else None),
                    elapsed=time.monotonic() - started,
                    detail=_compiled_detail(compiled) if error is None else None,
                )
        self._warmed_blocks.update(item.block_sigs)
        item.warm_hints.record(item.block_sigs, compiled)
        job.compiled[item.spec_index] = compiled
        job.remaining -= 1
        if job.remaining == 0:
            self._finish_group(job)

    def _dispatch_workers(self, *, defer_followers: bool = True) -> None:
        if not self._pending:
            return
        slots = self._available_slots()
        if slots <= 0:
            return
        diagnostics = current_run()
        if diagnostics is None:
            raise RuntimeError("parallel Craft scheduling requires an active run context")
        requests = self._ensure_requests_dir()
        worker_fn = "tiiny_export.exporters.common.craft.pipeline:_compile_graph_worker"

        while self._pending and self._available_slots() > 0:
            sigs_by_pos = {pos: item.block_sigs for pos, item in enumerate(self._pending)}
            chosen = select_next_craft_task(
                list(range(len(self._pending))),
                block_sigs=sigs_by_pos,
                compiling_blocks=self._compiling_blocks(),
                warmed_blocks=self._warmed_blocks,
                has_active=bool(self._active),
                defer_followers=defer_followers,
            )
            if chosen is None:
                break
            item = self._pending.pop(chosen)
            default_jobs = getattr(item.spec.compile_options, "jobs", 8)
            jobs_override = self.worker_jobs(default_jobs)
            kwargs = dict(item.worker_kwargs)
            if jobs_override != default_jobs:
                kwargs["jobs_override"] = jobs_override
            record = diagnostics.start_phase(
                "compile",
                item.spec.name,
                artifact_directory=item.artifact_directory,
            )
            request_path = requests / f"{item.task_id:03d}_{item.spec.name}.json"
            output_path = request_path.with_suffix(".pickle")
            log_path = diagnostics.directory / record["log"]
            process = start_task(worker_fn, kwargs, log=log_path, requests=requests, result=output_path)
            record["pid"] = process.pid
            diagnostics.save()
            self._active[process] = (item, record, output_path, time.monotonic())
            display = active_display()
            if display is not None:
                display.start_task(
                    f"craft:{item.task_id}",
                    label=item.spec.name,
                    kind="craft",
                    group=item.group_job.group_name,
                    pid=process.pid,
                    log_path=str(log_path),
                )

    def _reap_workers(self) -> bool:
        """Poll active Craft workers; materialize completed groups; return True if any finished."""
        from .pipeline import _restore_compiled_graph

        diagnostics = current_run()
        display = active_display()
        reaped = False
        for process, (item, record, output_path, started) in list(self._active.items()):
            code = process.poll()
            if code is None:
                continue
            reaped = True
            error: BaseException | None = None
            compiled: Any = None
            log_ref = diagnostics.directory / record["log"] if diagnostics is not None else record.get("log")
            try:
                if code:
                    raise RuntimeError(f"{item.spec.name} compile worker exited with {code}; see {log_ref}")
                with output_path.open("rb") as stream:
                    compiled = _restore_compiled_graph(pickle.load(stream), item.spec)
                self._warmed_blocks.update(item.block_sigs)
                item.warm_hints.record(item.block_sigs, compiled)
                job = item.group_job
                job.compiled[item.spec_index] = compiled
                job.remaining -= 1
            except Exception as failure:
                error = failure
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                job = item.group_job
                job.remaining -= 1
                was_failed = job.failed
                job.failed = True
                job.on_error(failure)
                self._errors.append(failure)
                if not was_failed and display is not None:
                    display.cancel_task(f"pack:{job.group_name}:{job.group_id}", detail="skipped (compile failed)")
                if self._fail_fast:
                    raise
            finally:
                elapsed = time.monotonic() - started
                if diagnostics is not None:
                    diagnostics.finish_phase(record, seconds=elapsed, error=error)
                if display is not None:
                    display.finish_task(
                        f"craft:{item.task_id}",
                        ok=(error is None),
                        error=(str(error) if error is not None else None),
                        log_path=str(log_ref) if log_ref is not None else None,
                        elapsed=elapsed,
                        detail=_compiled_detail(compiled) if error is None else None,
                    )
                del self._active[process]
        return reaped

    def _dispatch_materialization(self) -> None:
        from .pipeline import _transfer_compiled_graph

        # While compiles are still queued, keep at most 1 materializer running so compiles
        # are never starved; once all compiles are dispatched, allow up to _max_materialize
        # independent groups to materialize concurrently.
        mat_limit = 1 if self._pending else self._max_materialize
        while len(self._materializing) < mat_limit and self._available_slots() > 0:
            active_group_ids = {job.group_id for job, _, _, _ in self._materializing.values()}
            job = next(
                (
                    candidate
                    for candidate in self._groups
                    if not candidate.published
                    and not candidate.failed
                    and candidate.remaining == 0
                    and candidate.group_id not in active_group_ids
                ),
                None,
            )
            if job is None:
                return
            diagnostics = current_run()
            if diagnostics is None:
                raise RuntimeError("parallel Craft materialization requires an active run context")
            requests = self._ensure_requests_dir()
            identity = job.group_id
            compiled_path = requests / f"{job.group_name}_{identity}_compiled.pickle"
            with compiled_path.open("wb") as stream:
                pickle.dump(
                    tuple(_transfer_compiled_graph(graph) for graph in job.compiled),
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            cls = type(job.pipeline)
            mat_budget = mat_limit if not self._active and not self._pending else self._worker_budget
            mat_jobs = compute_worker_jobs(24, mat_budget)
            kwargs = dict(
                pipeline_class=f"{cls.__module__}:{cls.__qualname__}",
                pipeline_kwargs=job.pipeline.worker_kwargs(),
                cache_dir=str(job.cache_dir),
                compiled_path=str(compiled_path),
                output_dir=str(job.output_dir),
                bundle_kwargs=job.bundle_kwargs,
                jobs=mat_jobs,
            )
            output_path = requests / f"{job.group_name}_{identity}_bundle.pickle"
            record = diagnostics.start_phase("materialize", job.group_name, artifact_directory=job.output_dir)
            log_path = diagnostics.directory / record["log"]
            process = start_task(
                "tiiny_export.exporters.common.craft.pipeline:_materialize_bundle_worker",
                kwargs,
                log=log_path,
                requests=requests,
                result=output_path,
            )
            record["pid"] = process.pid
            diagnostics.save()
            self._materializing[process] = (job, record, output_path, time.monotonic())
            display = active_display()
            if display is not None:
                display.start_task(
                    f"pack:{job.group_name}:{identity}",
                    label=job.group_name,
                    kind="pack",
                    group=job.group_name,
                    pid=process.pid,
                    log_path=str(log_path),
                )

    def _reap_materialization(self) -> bool:
        diagnostics = current_run()
        display = active_display()
        reaped = False
        for process, (job, record, output_path, started) in list(self._materializing.items()):
            code = process.poll()
            if code is None:
                continue
            reaped = True
            error = None
            bundle: Any = None
            log_ref = diagnostics.directory / record["log"] if diagnostics is not None else record.get("log")
            try:
                if code:
                    raise RuntimeError(f"{job.group_name} materialize worker exited with {code}; see {log_ref}")
                with output_path.open("rb") as stream:
                    bundle = pickle.load(stream)
                # Only the parent changes deployment files or the authoritative manifest.
                job.on_complete(bundle)
                job.published = True
            except Exception as failure:
                error = failure
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                job.failed = True
                job.on_error(failure)
                self._errors.append(failure)
                if self._fail_fast:
                    raise
            finally:
                elapsed = time.monotonic() - started
                if diagnostics is not None:
                    diagnostics.finish_phase(record, seconds=elapsed, error=error)
                if display is not None:
                    display.finish_task(
                        f"pack:{job.group_name}:{job.group_id}",
                        ok=(error is None),
                        error=(str(error) if error is not None else None),
                        log_path=str(log_ref) if log_ref is not None else None,
                        elapsed=elapsed,
                        detail=_bundle_detail(bundle) if error is None else None,
                    )
                del self._materializing[process]
        return reaped

    def pump(self) -> None:
        """Non-blocking progress tick: reap completed Craft tasks and fill free slots."""
        if not self.has_work():
            return
        self._reap_workers()
        if self._max_concurrent != 1:
            self._reap_materialization()
            self._dispatch_materialization()
            self._dispatch_workers()

    def wait_all(self) -> None:
        """Drain all queued Craft groups with per-group publication."""
        if not self.has_work():
            self._raise_collected_errors()
            return
        try:
            if self._max_concurrent == 1:
                # Honor --max-concurrent 1 strictly: compile Craft graphs in-process
                # in leader-first affinity order.
                display = active_display()
                while self._pending:
                    sigs_by_pos = {pos: item.block_sigs for pos, item in enumerate(self._pending)}
                    chosen = select_next_craft_task(
                        list(range(len(self._pending))),
                        block_sigs=sigs_by_pos,
                        compiling_blocks=set(),
                        warmed_blocks=self._warmed_blocks,
                        has_active=False,
                    )
                    assert chosen is not None
                    item = self._pending.pop(chosen)
                    try:
                        self._run_serial_item(item)
                    except Exception as failure:
                        job = item.group_job
                        job.remaining -= 1
                        was_failed = job.failed
                        job.failed = True
                        job.on_error(failure)
                        self._errors.append(failure)
                        if not was_failed and display is not None:
                            display.cancel_task(
                                f"pack:{job.group_name}:{job.group_id}", detail="skipped (compile failed)"
                            )
                        if self._fail_fast:
                            raise
                for job in self._groups:
                    if not job.published and not job.failed and job.remaining == 0:
                        try:
                            self._finish_group(job)
                        except Exception as failure:
                            job.failed = True
                            self._errors.append(failure)
                            if self._fail_fast:
                                raise
                self._raise_collected_errors()
                return

            display = active_display()
            while self.has_work():
                reaped = self._reap_workers()
                reaped = self._reap_materialization() or reaped
                self._dispatch_materialization()
                # All stages are known now. Hints may prioritize work, never force idle slots.
                self._dispatch_workers(defer_followers=False)
                if display is not None:
                    display.refresh()
                if not reaped and self.has_work():
                    time.sleep(0.05)
        except BaseException as failure:
            self.cancel_all(failure)
            raise
        self._raise_collected_errors()

    def cancel_all(self, failure: BaseException | None = None) -> None:
        """Terminate any still-running Craft worker process groups cleanly."""
        self._cancelled = True
        diagnostics = current_run()
        display = active_display()
        processes = [*self._active, *self._materializing]
        try:
            stop_tasks(processes)
        finally:
            for _, (item, record, _, started) in list(self._active.items()):
                if diagnostics is not None:
                    diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=failure)
                    record["status"] = "cancelled"
                if failure is not None:
                    item.group_job.on_error(failure)
            for _, (job, record, _, started) in list(self._materializing.items()):
                if diagnostics is not None:
                    diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=failure)
                    record["status"] = "cancelled"
                if failure is not None:
                    job.on_error(failure)
            if diagnostics is not None:
                diagnostics.save()
            if display is not None:
                display.cancel_pending_tasks()
            self._active.clear()
            self._materializing.clear()
            self._pending.clear()
