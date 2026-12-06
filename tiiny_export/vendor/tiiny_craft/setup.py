"""Build configuration for tiiny-craft, including the fused C++ / OpenMP SSFP extension."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _BuildExt(build_ext):
    """Compile the C++17 SSFP extension with OpenMP when supported by the active toolchain."""

    def _supports_openmp(self) -> bool:
        if os.name == "nt":
            return False
        compiler = getattr(self.compiler, "compiler_cxx", None) or ["c++"]
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "omp_probe.cpp"
            out = Path(tmpdir) / "omp_probe.so"
            src.write_text("#include <omp.h>\nint probe() { return omp_get_max_threads(); }\n", encoding="utf-8")
            result = subprocess.run(
                [*compiler, "-O2", "-std=c++17", "-shared", "-fPIC", "-fopenmp", str(src), "-o", str(out)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return result.returncode == 0 and out.is_file()

    def build_extensions(self) -> None:
        use_openmp = self._supports_openmp()
        for ext in self.extensions:
            if os.name == "nt":
                ext.extra_compile_args = ["/O2", "/std:c++17"]
                ext.extra_link_args = []
            else:
                flags = ["-O3", "-std=c++17"]
                link_flags: list[str] = []
                if use_openmp:
                    flags.append("-fopenmp")
                    link_flags.append("-fopenmp")
                ext.extra_compile_args = flags
                ext.extra_link_args = link_flags
        super().build_extensions()


setup(
    ext_modules=[
        Extension(
            "tiiny_craft.weights._ssfp_native",
            sources=["tiiny_craft/weights/_ssfp_native.cpp"],
            language="c++",
        )
    ],
    cmdclass={"build_ext": _BuildExt},
)
