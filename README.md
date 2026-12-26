# Tiiny Export (Beta)

Model export, offline quantization, and native NPU compilation toolkit for **Tiiny Pocket**.

## Change Log

- [2026/12/21] Compilers update to 0.2.0, please update your compiler & whl package to the latest.
- [2026/12/06] Tiiny-export project init.

## Key Features

- **Multi-Modal Exporters**: 80+ built-in exporters across LLM, VLM, embedding/reranker, OCR, image generation, TTS, and ASR ([Supported Models](docs/models/README.md)).
- **Custom Model Graphs**: Define your own static NPU graphs and weight bindings in Python with [`tiiny_craft`](tiiny_export/vendor/tiiny_craft/README.md) ([Craft Guide](docs/exporter/craft.md)).
- **Offline Quantization**: 4–8 bit weights (`--weight-bits` / `--int8`), 8/16-bit activations (`--act-bits`), and per-group (`--quant-groups`) quantization; BF16 checkpoints are recommended for conversion.
- **Cross-Platform Export & On-Device Demos**: Offline compilation on Linux (`x86_64` / `aarch64`) and macOS (`arm64`), with Tiiny Pocket runtime demos in [`tiiny_example`](tiiny_export/vendor/tiiny_example/README.md).

## Contents

- [Key Features](#key-features)
- [Installation](#installation)
  - [Option 1: Docker Container](#option-1-docker-container-linux-x86_64--aarch64)
  - [Option 2: Host Wheel Installation](#option-2-host-wheel-installation-no-docker--linux-x86_64--aarch64-or-macos-arm64)
- [Export Models](#export-models)
- [Output Directory](#output-directory)
- [Run Exported Packages on Tiiny Pocket](#run-exported-packages-on-tiiny-pocket-tiiny_example)
- [Documentation](#documentation)
- [License](#license)

## Installation

> **Prerequisites**: Python 3.12–3.14 (`>=3.12,<3.15`)
>
> | Target Platform | Runtime Baseline | Docker Image (`docker.io/tiinyinc/tiiny_export_env`) | Compiler Environment Wheel (PyPI) |
> |---|---|---|---|
> | Linux `x86_64` (CUDA 12.9.1) | Ubuntu 24.04 (`glibc >= 2.39`) | `tiinyinc/tiiny_export_env:cuda-latest` | `tiiny-export-env` (`cp312` / `cp313` / `cp314`) |
> | Linux `x86_64` (CPU) | Ubuntu 24.04 (`glibc >= 2.39`) | `tiinyinc/tiiny_export_env:cpu-latest` | `tiiny-export-env` (`cp312` / `cp313` / `cp314`) |
> | Linux `aarch64` (CPU) | Ubuntu 24.04 (`glibc >= 2.39`) | `tiinyinc/tiiny_export_env:cpu-latest` (multi-arch) | `tiiny-export-env` (`cp312` / `cp313` / `cp314`) |
> | macOS `arm64` (Apple Silicon) | macOS 14+, Xcode CLT | _Not required_ | `tiiny-export-env` (`cp312` / `cp313` / `cp314`) |


Choose **one** of the two setup paths below (`Option 1: Docker Container` or `Option 2: Host Wheel Installation`).

---

### Option 1: Docker Container (Linux `x86_64` / `aarch64`)

1. **Pull & Start Container**
   ```bash
   # CUDA image (Linux x86_64)
   docker pull tiinyinc/tiiny_export_env:cuda-latest
   docker run -it --name tiiny_export \
     -v <model-dir>:<model-dir> \
     --gpus all \
     tiinyinc/tiiny_export_env:cuda-latest bash

   # Or CPU multi-arch image (Linux x86_64 / aarch64)
   # docker pull tiinyinc/tiiny_export_env:cpu-latest
   # docker run -it --name tiiny_export_cpu -v <model-dir>:<model-dir> tiinyinc/tiiny_export_env:cpu-latest bash
   ```

2. **Install Build Extras & Clone Project** (`uv >= 0.8`)
   ```bash
   apt-get update && apt-get install -y git cmake ninja-build

   git clone https://github.com/Tiiny-AI/tiiny-export.git
   cd tiiny-export

   uv venv --python 3.12
   source .venv/bin/activate

   # CUDA environment (Linux x86_64) — installs tiiny-export and tiiny-craft:
   uv sync
   # Or CPU-only environment (Linux x86_64 CPU / aarch64):
   # uv sync --extra cpu
   # Optional dev tools: add `--extra dev`
   ```

---

### Option 2: Host Wheel Installation (No Docker — Linux `x86_64` / `aarch64` or macOS `arm64`)

1. **System Prerequisites**
   - **Linux**: Ubuntu 24.04+ (`glibc >= 2.39`), Python 3.12–3.14, `git`, `build-essential`, `cmake`, `ninja-build`, `python3-dev`.
   - **macOS `arm64`**: Apple Silicon Mac running macOS 14+, Python 3.12–3.14, `git`, `cmake`, `ninja`, and **Xcode Command Line Tools** (`xcode-select --install`). Note that the macOS wheel is for offline model export and compilation and does not include an NPU hardware driver.

2. **Clone Project & Install Environment + Compiler Wheel** (`uv >= 0.8`)
   ```bash
   git clone https://github.com/Tiiny-AI/tiiny-export.git
   cd tiiny-export

   uv venv --python 3.12   # 3.12, 3.13, or 3.14
   source .venv/bin/activate

   # CUDA environment (Linux x86_64) + companion compiler wheel:
   uv sync --extra env
   # Or CPU-only environment (Linux x86_64 CPU / aarch64 / macOS arm64) + compiler wheel:
   # uv sync --extra cpu --extra env
   # Optional dev tools: add `--extra dev`
   #
   # If installing from local wheel files instead of PyPI:
   # uv pip install --find-links /path/to/wheels tiiny-export-env
   ```

> **Note on `cpu`, `cuda`, and `env` extras**: `--extra cpu` selects CPU PyTorch wheels (`torch>=2.4,<3`, `torchvision>=0.19`, `torchaudio>=2.4,<3` from the PyTorch CPU index on Linux/Windows, and standard CPU PyTorch on macOS), while `cuda` / default selects CUDA-enabled wheels. They are mutually exclusive—do not use `--all-extras`. `--extra env` installs `tiiny-export-env` (which automatically pulls the platform-matched `tiiny-export-toolchain` wheel) for host setups without Docker; omit `--extra env` inside the Docker image since `/opt` already bundles the compiler toolchain. `uv sync --extra cpu --extra env` works out of the box on Linux `x86_64`, Linux `aarch64`, and macOS `arm64`.

---

## Export Models

For full documentation navigation, see [docs/README.md](docs/README.md), which covers architecture, basic usage, FAQs, the model family page, and the development guide.

`tiiny-export` uses the native **Craft** backend across all supported model families (LLM, VLM, embedding/reranker, OCR, image generation, TTS, and ASR — see [docs/models/README.md](docs/models/README.md) for per-model coverage), publishing native Craft bundles with unified `<component>/{weights.bin,weights.bin.json}` weight manifests.

**Example: Export Qwen3-0.6B**

```bash
tiiny-export \
  --model-type qwen3_0.6b \
  --model-dir <path-to-hf-model>
```

> 💡 **Tip**: Increase `--max-concurrent` to parallelize tasks, but note that higher values will increase memory usage.

**Example: Export Qwen3 MoE with per-group quantization**

```bash
tiiny-export \
   --model-type qwen3_30b_a3b \
   --model-dir <path-to-hf-model> \
   --quant-groups 'attention=8,moe=4'
```

`--quant-groups` applies to the exporter path and controls group-specific quantization. Accepted group names differ by model family (Qwen3 MoE takes `attention` and `moe`, not `ffn`); see the [model page](docs/models/README.md).

## Output Directory

By default, intermediate build and compilation artifacts are saved in `work_dirs/`, while packaged runtime outputs are saved in `output/`.

These directories are preserved after export for incremental reuse.

## Run Exported Packages on Tiiny Pocket (`tiiny_example`)

Reference terminal demos for running exported packages on **Tiiny Pocket** are bundled under [tiiny_export/vendor/tiiny_example](tiiny_export/vendor/tiiny_example/README.md) (covering LLM, VLM, OCR, embedding/reranker, image generation, TTS, and ASR families).

> **Prerequisites**: Tiiny Pocket (`Linux aarch64` with NPU kernel driver) and **Python 3.12–3.14** (a C++20 compiler is only needed when building [`tiiny-runtime-base`](tiiny_export/vendor/tiiny_runtime/README.md) from source instead of installing a prebuilt wheel).

1. **Copy the exported package** (`output/<package-name>/`, containing `config.json`, HMM graphs, weight packages, and tokenizer/processor assets) to Tiiny Pocket over SSH.

   SSH needs device service 0.1.62 or later. Enable it once from your computer with the
   [Tiiny CLI](https://dev.tiiny.ai/#/api-reference-ssh) (accept the agreement, enter the
   device password, give your public key):
   ```bash
   tiiny ssh enable
   tiiny ssh status        # prints the login command
   ```
   Then copy the package. Large packages belong on `/data` (the user-data volume, available
   while the device is unlocked); `/home` is a small overlay:
   ```bash
   ssh -p 3588 tiiny@<device-ip> 'mkdir -p /data/tiiny-export'
   scp -P 3588 -r output/<package-name> tiiny@<device-ip>:/data/tiiny-export/
   ssh -p 3588 tiiny@<device-ip>
   ```
   Before installing anything on the device, read
   [Keep Tiiny system components intact](https://dev.tiiny.ai/#/api-reference-ssh).

   The device's system Python is 3.11. Install [uv](https://docs.astral.sh/uv/) for the
   `tiiny` user (`curl -LsSf https://astral.sh/uv/install.sh | sh`); `uv venv --python 3.12`
   in the next step then downloads Python 3.12 for you.

2. **Install `tiiny_example` on Tiiny Pocket** (`tiiny_example` is pure Python and depends on the standalone open-source [`tiiny-runtime-base`](tiiny_export/vendor/tiiny_runtime/README.md) package; no external SDK or `LD_LIBRARY_PATH` needed)
   ```bash
   cd tiiny_export/vendor/tiiny_example
   uv venv --python 3.12   # 3.12, 3.13, or 3.14
   uv sync
   source .venv/bin/activate
   ```

3. **Run a Demo (Example: Qwen3-0.6B)**
   ```bash
   python -m tiiny_example.llm.common.demo \
     --model-dir <path-to-exported-package> \
     --prompt "Introduce yourself." \
     --max-new-tokens 128
   ```

See [tiiny_export/vendor/tiiny_example/README.md](tiiny_export/vendor/tiiny_example/README.md) for the full list of supported model families and per-family demo commands.

## Documentation

- [Documentation Index](docs/README.md) — architecture, getting started, CLI reference, troubleshooting, and development guide
- [Supported Models](docs/models/README.md) — per-family export stages, buckets, and commands across LLM, VLM, OCR, embedding/reranker, image generation, TTS, and ASR
- [Craft Graph API (`tiiny_craft`)](tiiny_export/vendor/tiiny_craft/README.md) — build custom static NPU graphs, weight bindings, and multi-bucket bundles
- [Direct NPU Runtime (`tiiny_runtime`)](tiiny_export/vendor/tiiny_runtime/README.md) — standalone open-source C++20 + `pybind11` NPU runtime
- [TiinyExample Runtime Demos](tiiny_export/vendor/tiiny_example/README.md) — pure-Python on-device inference demos and runtime conventions

## License

Tiiny Export's original code is licensed under the [Apache License 2.0](LICENSE).
Copyright 2026 Tiiny Inc.

Third-party code and vendored components retain their respective licenses and
copyright notices. See the [LLM attribution inventory](tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt),
the [embedding attribution inventory](tiiny_export/exporters/embedding/THIRD_PARTY_NOTICES.txt),
the [OCR attribution inventory](tiiny_export/exporters/ocr/THIRD_PARTY_NOTICES.txt),
the [image generation attribution inventory](tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt),
and the notices accompanying each component.

Model weights, tokenizers, and other model assets are subject to their own terms;
consult the applicable [model documentation](docs/models/README.md) and upstream
license before distributing generated runtime packages.
