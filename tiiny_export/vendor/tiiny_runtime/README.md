# tiiny-runtime-base (`tiiny_runtime`)

Open-source C++20 + `pybind11` direct NPU runtime for **Tiiny Pocket (`Linux aarch64`)**.

Talks directly to the Linux NPU kernel driver via `ioctl` with **zero external runtime SDK or `LD_LIBRARY_PATH` dependencies**, and only depends on `numpy` at Python runtime.

## Install

### Prebuilt Wheel (Recommended for End Users)

Prebuilt `manylinux_2_36_aarch64` wheels for Python 3.12–3.14 are published on PyPI (no C++ compiler required):

```bash
pip install tiiny-runtime-base
```

### Build from Source

Requires a C++20 compiler (`g++` / `clang++`), `cmake` (≥ 3.18), and Python 3.12–3.14:

```bash
cd tiiny_export/vendor/tiiny_runtime
pip install .
```

## Architecture

```text
Python caller (tiiny_example / custom app)
        │
tiiny_runtime (_api.py) -> pybind11 module (_xh2_direct)
        │
csrc/bindings.cpp          # pybind11 bindings + structured Python exception translators
csrc/direct/               # Direct NPU ioctl runtime (device, artifact, weights, graph, fast_mem)
        │
Linux NPU kernel driver
```
