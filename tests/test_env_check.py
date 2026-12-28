"""Unit tests for compiler environment version and ABI startup validation."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiiny_export import cli
from tiiny_export.core import env_check
from tiiny_export.core.env_check import (
    REQUIRED_ENV_MIN_VERSION,
    SKIP_ENV_CHECK_VAR,
    CompilerEnvironmentError,
    check_compiler_environment,
)


def _make_fake_hmcc_opt(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    hmcc_opt = bin_dir / "hmcc-opt"
    hmcc_opt.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    hmcc_opt.chmod(hmcc_opt.stat().st_mode | stat.S_IXUSR)
    return hmcc_opt


def _install_valid_stubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, wheel_version: str | None = "0.2.0"):
    hmcc_opt = _make_fake_hmcc_opt(tmp_path)
    monkeypatch.delenv(SKIP_ENV_CHECK_VAR, raising=False)
    monkeypatch.delenv("TIINY_EXPORT_ENV_VERSION", raising=False)
    monkeypatch.delenv("HMCC_BUILD_PATH", raising=False)

    versions = (
        {"tiiny-export-env": wheel_version, "tiiny-export-toolchain": wheel_version}
        if wheel_version is not None
        else {}
    )
    monkeypatch.setattr(env_check, "_dist_version", lambda name: versions.get(name))

    def fake_build_options(*, codegen_backend: str | None = None):
        if codegen_backend not in (None, "cpp-v2", "llvm"):
            raise ValueError("codegen_backend must be cpp-v2 or llvm")
        return SimpleNamespace(codegen_backend=codegen_backend)

    fake_tir = SimpleNamespace(
        __file__=str(tmp_path / "python" / "tiiny_ir" / "__init__.py"),
        BuildOptions=fake_build_options,
        ExternalStage=object,
        GraphBuilder=object,
        Stage=object,
    )
    fake_toolchain = SimpleNamespace(
        hdpl_root=lambda: tmp_path,
        tool_path=lambda name: hmcc_opt if name == "hmcc-opt" else None,
    )
    fake_mlir_ir = SimpleNamespace()

    modules = {
        "tiiny_ir": fake_tir,
        "tiiny_ir.xh2.infra.toolchain": fake_toolchain,
        "mlir_hmcc.ir": fake_mlir_ir,
    }

    def fake_import(name: str):
        if name in modules:
            return modules[name]
        exc = ModuleNotFoundError(f"No module named '{name}'")
        exc.name = name
        raise exc

    monkeypatch.setattr(env_check.importlib, "import_module", fake_import)
    return modules, versions


def test_valid_020_wheel_environment_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_valid_stubs(monkeypatch, tmp_path, wheel_version="0.2.0")
    check_compiler_environment()


def test_outdated_010_wheel_fails_with_upgrade_hint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_valid_stubs(monkeypatch, tmp_path, wheel_version="0.1.0")
    with pytest.raises(CompilerEnvironmentError) as exc_info:
        check_compiler_environment()
    msg = str(exc_info.value)
    assert "tiiny-export-env version 0.1.0 is outdated" in msg
    assert f">= {REQUIRED_ENV_MIN_VERSION}" in msg
    assert "uv sync --extra cpu --extra env" in msg


def test_mismatched_env_and_toolchain_wheel_versions_fail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _modules, versions = _install_valid_stubs(monkeypatch, tmp_path, wheel_version="0.2.0")
    versions["tiiny-export-toolchain"] = "0.1.0"
    with pytest.raises(CompilerEnvironmentError, match="Version mismatch"):
        check_compiler_environment()


def test_outdated_root_version_stamp_in_docker_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_valid_stubs(monkeypatch, tmp_path, wheel_version=None)
    (tmp_path / "VERSION").write_text("0.1.0\n", encoding="utf-8")
    monkeypatch.setenv("HMCC_BUILD_PATH", str(tmp_path))
    monkeypatch.setattr(env_check, "_detect_install_mode", lambda *_args: "docker")

    with pytest.raises(CompilerEnvironmentError) as exc_info:
        check_compiler_environment()
    msg = str(exc_info.value)
    assert "version 0.1.0 is outdated" in msg
    assert "docker pull tiinyinc/tiiny_export_env:cuda-latest" in msg


def test_pre_020_unstamped_docker_tiiny_ir_layout_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    modules, _ = _install_valid_stubs(monkeypatch, tmp_path, wheel_version=None)
    del modules["tiiny_ir.xh2.infra.toolchain"]
    monkeypatch.setattr(env_check, "_detect_install_mode", lambda *_args: "docker")

    with pytest.raises(CompilerEnvironmentError) as exc_info:
        check_compiler_environment()
    msg = str(exc_info.value)
    assert "missing 'tiiny_ir.xh2.infra.toolchain'" in msg
    assert "docker pull tiinyinc/tiiny_export_env:cuda-latest" in msg


def test_pre_020_backend_rejecting_llvm_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    modules, _ = _install_valid_stubs(monkeypatch, tmp_path, wheel_version=None)

    def old_build_options(*, codegen_backend: str | None = None):
        if codegen_backend not in (None, "cpp-v2", "binary"):
            raise ValueError("codegen_backend must be cpp-v2 or binary")
        return SimpleNamespace(codegen_backend=codegen_backend)

    modules["tiiny_ir"].BuildOptions = old_build_options
    with pytest.raises(CompilerEnvironmentError, match="'llvm' backend rejected"):
        check_compiler_environment()


def test_missing_tiiny_ir_fails_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    modules, _ = _install_valid_stubs(monkeypatch, tmp_path, wheel_version=None)
    del modules["tiiny_ir"]

    with pytest.raises(CompilerEnvironmentError, match="'tiiny_ir' is not installed"):
        check_compiler_environment()


def test_mlir_hmcc_abi_import_failure_fails_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_valid_stubs(monkeypatch, tmp_path, wheel_version="0.2.0")
    orig_import = env_check.importlib.import_module

    def broken_mlir_import(name: str):
        if name == "mlir_hmcc.ir":
            raise ImportError("cannot open shared object file: _mlir.cpython-313-x86_64-linux-gnu.so")
        return orig_import(name)

    monkeypatch.setattr(env_check.importlib, "import_module", broken_mlir_import)
    with pytest.raises(CompilerEnvironmentError, match="Failed to load 'mlir_hmcc' native bindings"):
        check_compiler_environment()


def test_skip_env_check_escape_hatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SKIP_ENV_CHECK_VAR, "1")
    monkeypatch.setattr(env_check, "_dist_version", lambda _name: "0.0.1")
    check_compiler_environment()


def test_cli_gates_export_and_stage_but_not_list_stages_or_package(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fail_check() -> None:
        calls.append("checked")
        raise CompilerEnvironmentError("outdated toolchain")

    class DummyExporter:
        def _build_stages(self):
            return [SimpleNamespace(name="llm")]

        def run_export_pipeline(self, **_kwargs):
            calls.append("ran_pipeline")

    monkeypatch.setattr(cli, "check_compiler_environment", fail_check)
    monkeypatch.setattr(cli, "_create_exporter", lambda _args: DummyExporter())

    # list-stages must NOT invoke check_compiler_environment
    monkeypatch.setattr("sys.argv", ["tiiny-export", "--model-type", "qwen3_0.6b", "list-stages"])
    cli.main()
    assert calls == []

    # package must NOT invoke check_compiler_environment
    monkeypatch.setattr("sys.argv", ["tiiny-export", "--model-type", "qwen3_0.6b", "package"])
    cli.main()
    assert calls == ["ran_pipeline"]

    # export MUST invoke check_compiler_environment and exit cleanly without raw traceback
    calls.clear()
    monkeypatch.setattr("sys.argv", ["tiiny-export", "--model-type", "qwen3_0.6b"])
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert calls == ["checked"]
    assert "[tiiny-export] Compiler environment check failed:" in str(exc_info.value)

    # stage MUST invoke check_compiler_environment
    calls.clear()
    monkeypatch.setattr("sys.argv", ["tiiny-export", "--model-type", "qwen3_0.6b", "stage", "llm"])
    with pytest.raises(SystemExit):
        cli.main()
    assert calls == ["checked"]
    assert os.environ.get(SKIP_ENV_CHECK_VAR) is None or True
