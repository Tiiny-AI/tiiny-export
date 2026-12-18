"""Startup version and ABI compatibility checks for the Craft/HMCC compiler environment."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
import re
import shutil
import sys
from pathlib import Path


logger = logging.getLogger(__name__)

REQUIRED_ENV_MIN_VERSION = "0.2.0"
SKIP_ENV_CHECK_VAR = "TIINY_EXPORT_SKIP_ENV_CHECK"

_ENV_DIST = "tiiny-export-env"
_TOOLCHAIN_DIST = "tiiny-export-toolchain"


class CompilerEnvironmentError(RuntimeError):
    """Raised when the installed HMCC / tiiny_ir compiler environment is missing or incompatible."""


def _should_skip_check() -> bool:
    raw = os.environ.get(SKIP_ENV_CHECK_VAR, "").strip().lower()
    return raw in {"1", "true", "yes"}


def _detect_install_mode(dist_env_ver: str | None, dist_tc_ver: str | None) -> str:
    if dist_env_ver is not None or dist_tc_ver is not None:
        return "wheel"
    hmcc_build_path = os.environ.get("HMCC_BUILD_PATH", "").strip()
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return "docker"
    if hmcc_build_path == "/opt" or Path("/opt/bin/hmcc-opt").is_file():
        return "docker"
    if hmcc_build_path:
        return "custom"
    return "wheel"


def _format_env_error(reason: str, *, mode: str) -> str:
    if mode == "docker":
        remediation = (
            f"Detected an outdated or incomplete Docker compiler image (requires >= {REQUIRED_ENV_MIN_VERSION}).\n"
            "Pull and restart with the matching image:\n"
            "  docker pull tiinyinc/tiiny_export_env:cuda-latest   # or :cpu-latest"
        )
    elif mode == "custom":
        remediation = (
            f"Detected a custom HMCC toolchain via HMCC_BUILD_PATH (requires >= {REQUIRED_ENV_MIN_VERSION}).\n"
            "Update and rebuild your local hmcc / tiiny_ir checkout, or install the prebuilt wheel:\n"
            f'  uv pip install -U "{_ENV_DIST}>={REQUIRED_ENV_MIN_VERSION}"'
        )
    else:
        remediation = (
            f"Install or upgrade the compiler environment package (requires >= {REQUIRED_ENV_MIN_VERSION}):\n"
            "  uv sync --extra cpu --extra env\n"
            f'  # or: uv pip install -U "{_ENV_DIST}>={REQUIRED_ENV_MIN_VERSION}"'
        )
    bypass = f"(Set {SKIP_ENV_CHECK_VAR}=1 to bypass this check when testing custom toolchain builds.)"
    return f"{reason}\n\n{remediation}\n{bypass}"


def _dist_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_version_tuple(raw: str) -> tuple[int, int, int] | None:
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[a-zA-Z0-9.+_-]*)?\s*$", raw)
    if match is None:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    micro = int(match.group(3) or 0)
    return (major, minor, micro)


def _check_version_floor(raw_version: str, *, label: str, mode: str) -> None:
    min_tuple = _parse_version_tuple(REQUIRED_ENV_MIN_VERSION)
    assert min_tuple is not None
    parsed = _parse_version_tuple(raw_version)
    if parsed is None:
        raise CompilerEnvironmentError(
            _format_env_error(f"Invalid version string {raw_version!r} reported by {label}.", mode=mode)
        )
    if parsed < min_tuple:
        raise CompilerEnvironmentError(
            _format_env_error(
                f"{label} version {raw_version} is outdated; tiiny-export requires >= {REQUIRED_ENV_MIN_VERSION}.",
                mode=mode,
            )
        )


def _read_root_version_file(root: Path | None) -> str | None:
    if root is None:
        return None
    version_file = root / "VERSION"
    if not version_file.is_file():
        return None
    text = version_file.read_text(encoding="utf-8", errors="replace").strip()
    return text.splitlines()[0].strip() if text else None


def check_compiler_environment() -> None:
    """Verify compiler package versions, ``tiiny_ir`` 0.2+ API layout, ``mlir_hmcc`` ABI, and ``hmcc-opt``."""
    if _should_skip_check():
        logger.info("Skipping compiler environment check (%s is set)", SKIP_ENV_CHECK_VAR)
        return

    env_ver = _dist_version(_ENV_DIST)
    tc_ver = _dist_version(_TOOLCHAIN_DIST)
    mode = _detect_install_mode(env_ver, tc_ver)

    # 1. Check pip wheel metadata when installed via tiiny-export-env / tiiny-export-toolchain.
    if env_ver is not None or tc_ver is not None:
        if env_ver is None:
            raise CompilerEnvironmentError(
                _format_env_error(
                    f"Package '{_TOOLCHAIN_DIST}=={tc_ver}' is installed without '{_ENV_DIST}'.",
                    mode="wheel",
                )
            )
        if tc_ver is None:
            raise CompilerEnvironmentError(
                _format_env_error(
                    f"Package '{_ENV_DIST}=={env_ver}' is installed without '{_TOOLCHAIN_DIST}'.",
                    mode="wheel",
                )
            )
        if _parse_version_tuple(env_ver) != _parse_version_tuple(tc_ver) or env_ver.strip() != tc_ver.strip():
            raise CompilerEnvironmentError(
                _format_env_error(
                    f"Version mismatch between '{_ENV_DIST}=={env_ver}' and '{_TOOLCHAIN_DIST}=={tc_ver}'.",
                    mode="wheel",
                )
            )
        _check_version_floor(env_ver, label=_ENV_DIST, mode="wheel")

    # 2. Check explicit environment / toolchain root version stamps (Docker /opt/VERSION or env var).
    env_stamp = os.environ.get("TIINY_EXPORT_ENV_VERSION", "").strip()
    if env_stamp:
        _check_version_floor(env_stamp, label="TIINY_EXPORT_ENV_VERSION", mode=mode)

    hmcc_root_env = os.environ.get("HMCC_BUILD_PATH", "").strip()
    initial_root = Path(hmcc_root_env) if hmcc_root_env else (Path("/opt") if Path("/opt/VERSION").is_file() else None)
    root_stamp = _read_root_version_file(initial_root)
    if root_stamp:
        _check_version_floor(root_stamp, label=f"Toolchain ({initial_root / 'VERSION'})", mode=mode)

    # 3. Check tiiny_ir presence and 0.2.0+ refactored module/backend contract.
    try:
        tir = importlib.import_module("tiiny_ir")
    except ModuleNotFoundError as exc:
        if exc.name == "tiiny_ir" or (exc.name and exc.name.startswith("tiiny_ir.")):
            raise CompilerEnvironmentError(
                _format_env_error(
                    "Compiler frontend 'tiiny_ir' is not installed or not on PYTHONPATH.",
                    mode=mode,
                )
            ) from exc
        raise

    tir_origin = getattr(tir, "__file__", None) or "<unknown>"
    try:
        toolchain_mod = importlib.import_module("tiiny_ir.xh2.infra.toolchain")
    except ModuleNotFoundError as exc:
        raise CompilerEnvironmentError(
            _format_env_error(
                f"Incompatible pre-{REQUIRED_ENV_MIN_VERSION} 'tiiny_ir' package layout at {tir_origin} "
                "(missing 'tiiny_ir.xh2.infra.toolchain').",
                mode=mode,
            )
        ) from exc

    hdpl_root_fn = getattr(toolchain_mod, "hdpl_root", None)
    tool_path_fn = getattr(toolchain_mod, "tool_path", None)
    missing_symbols = [
        sym for sym in ("BuildOptions", "ExternalStage", "GraphBuilder", "Stage") if not hasattr(tir, sym)
    ]
    if not callable(hdpl_root_fn) or not callable(tool_path_fn) or missing_symbols:
        detail = f"missing {', '.join(missing_symbols)}" if missing_symbols else "incomplete toolchain helpers"
        raise CompilerEnvironmentError(
            _format_env_error(
                f"Incompatible 'tiiny_ir' API at {tir_origin} ({detail}); "
                f"requires compiler environment >= {REQUIRED_ENV_MIN_VERSION}.",
                mode=mode,
            )
        )

    try:
        tir.BuildOptions(codegen_backend="llvm")
    except (TypeError, ValueError) as exc:
        raise CompilerEnvironmentError(
            _format_env_error(
                f"Incompatible 'tiiny_ir' backend contract at {tir_origin} ('llvm' backend rejected: {exc}); "
                f"requires compiler environment >= {REQUIRED_ENV_MIN_VERSION}.",
                mode=mode,
            )
        ) from exc

    resolved_root: Path | None = None
    try:
        resolved_root = Path(hdpl_root_fn())
    except Exception:
        resolved_root = None
    if resolved_root is not None and resolved_root != initial_root:
        resolved_stamp = _read_root_version_file(resolved_root)
        if resolved_stamp:
            _check_version_floor(resolved_stamp, label=f"Toolchain ({resolved_root / 'VERSION'})", mode=mode)

    # 4. Check mlir_hmcc CPython ABI extension loading and hmcc-opt binary presence.
    try:
        importlib.import_module("mlir_hmcc.ir")
    except ImportError as exc:
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        extra_note = ""
        if mode == "docker" and (sys.version_info.major, sys.version_info.minor) != (3, 12):
            extra_note = (
                f" Note: the Docker image bundles '/opt/python' bindings for system Python 3.12, "
                f"whereas the active interpreter is Python {py_ver}."
            )
        raise CompilerEnvironmentError(
            _format_env_error(
                f"Failed to load 'mlir_hmcc' native bindings for Python {py_ver} ({exc}).{extra_note}",
                mode=mode,
            )
        ) from exc

    hmcc_opt: Path | None = None
    try:
        candidate = tool_path_fn("hmcc-opt")
        if candidate is not None:
            hmcc_opt = Path(candidate)
    except Exception:
        hmcc_opt = None
    if hmcc_opt is None or not hmcc_opt.is_file():
        which_opt = shutil.which("hmcc-opt")
        hmcc_opt = Path(which_opt) if which_opt else None
    if hmcc_opt is None or not os.access(hmcc_opt, os.X_OK):
        raise CompilerEnvironmentError(
            _format_env_error(
                "Compiler binary 'hmcc-opt' was not found or is not executable in the active toolchain.",
                mode=mode,
            )
        )
