import os
import platform
from typing import Optional

import onnxruntime as ort


def _get_arch() -> str:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64", "x86"}:
        return "x86"
    if machine in {"aarch64", "arm64"}:
        return "aarch64"
    return machine


def _get_num_cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return os.cpu_count() or 1


def create_optimized_session(model_path: str, profile_filename: Optional[str] = None) -> ort.InferenceSession:
    num_cores = _get_num_cores()
    arch = _get_arch()
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.add_session_config_entry("session.disable_cpu_ep_fallback", "0")
    sess_options.enable_mem_pattern = True
    sess_options.enable_cpu_mem_arena = True
    sess_options.add_session_config_entry("session.allow_intra_op_spinning", "1")
    sess_options.add_session_config_entry("session.allow_inter_op_spinning", "1")

    if profile_filename is not None:
        sess_options.enable_profiling = True
        sess_options.profile_file_prefix = profile_filename

    if arch == "x86":
        sess_options.intra_op_num_threads = min(4, num_cores)  # Intra-op parallelism
        sess_options.inter_op_num_threads = min(2, num_cores)  # Inter-op parallelism
        sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        arena_extend_strategy = "kNextPowerOfTwo"
    elif arch == "aarch64":
        sess_options.intra_op_num_threads = 6
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        arena_extend_strategy = "kSameAsRequested"
    else:
        sess_options.intra_op_num_threads = min(2, num_cores)
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        arena_extend_strategy = "kSameAsRequested"

    providers = [
        (
            "CPUExecutionProvider",
            {
                "enable_cpu_mem_arena": True,
                "arena_extend_strategy": arena_extend_strategy,
            },
        )
    ]

    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

    return session
