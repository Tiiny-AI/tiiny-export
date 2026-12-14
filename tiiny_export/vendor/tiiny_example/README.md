# TiinyExample

Terminal demos for `tiiny_export` runtime packages. Supports **LLM, OCR, embedding/reranker, and image generation** models.

## Install

Requires **Tiiny Pocket (`Linux aarch64`)** and **Python 3.12–3.14**. `tiiny_example` is a **pure-Python** package that depends on the standalone open-source direct NPU runtime [`tiiny-runtime-base`](../tiiny_runtime/README.md) (`tiiny_runtime`).

```bash
uv venv --python 3.12   # 3.12, 3.13, or 3.14
uv sync
source .venv/bin/activate
```

Alternatively, use `pip install -e .` in an existing Python 3.12–3.14 environment (`tiiny-runtime-base` is installed automatically from PyPI as a prebuilt wheel with no C++ compiler required).

> Only core runtime dependencies (`tiiny-runtime-base`, `torch`, `torchvision`, `transformers`, `safetensors`, `pillow`, `numpy`, `sentencepiece`) are installed by default. If a specific model requires extra packages (e.g. `diffusers`, `onnxruntime`, `opencv-python-headless`, `mistral-common`), see that model's README.

## Architecture

`tiiny_example` stays pure Python (`py3-none-any`) and delegates all NPU device operations to the standalone [`tiiny-runtime-base`](../tiiny_runtime/README.md) package (`tiiny_runtime`), which talks directly to the Linux NPU kernel driver via `ioctl` with zero external SDK or `LD_LIBRARY_PATH` dependencies.

```text
<family>/<model>/{model.py, demo.py}        # Model orchestration, tokenization, sampling, tiling
        │
tiiny_example/common/session.py             # PortMap, HmSession, CraftSession, install_weight_packages
tiiny_example/image_gen/common/graph.py     # Graph / TokenBucket wrapper for DiT / diffusion models
        │
tiiny_runtime (../tiiny_runtime/)           # Standalone C++20 + pybind11 direct NPU runtime package
        │
Linux NPU kernel driver
```

- **`HmSession` / `CraftSession` (`tiiny_example/common/session.py`)**:
  - Parses Craft `*.ports.json` via `PortMap` to map logical inputs/outputs, shared inputs, KV/state caches, and `sdk_scratch`.
  - Uses zero-copy `torch.from_numpy(...)` for outputs and on-device `zero_input(...)` for `sdk_scratch` and `reset_caches()` (zero host buffer allocation and zero PCIe H2D traffic).
  - Exposes `set_input_slice`, `get_output_slice`, and `copy_input_slice` for partial-buffer transfers and on-device KV/token shifts.
- **Native runtime internals, exceptions, and env vars**: see [tiiny_runtime/README.md](../tiiny_runtime/README.md).


## Supported families

Use an exported runtime package containing `config.json`, HMM graphs, embeddings and
tokenizer/processor assets. Follow the linked README for each demo.

| Export model types | Runtime |
| --- | --- |
| `qwen3_0.6b`, `qwen3_4b`, `qwen3_8b`, `qwen3_30b_a3b` | [llm/common](tiiny_example/llm/common/README.md) |
| `llama_3.1_8b`, `llama_3.2_1b`, `llama_3.2_3b`, `minicpm5_1b` | [llm/common](tiiny_example/llm/common/README.md) |
| `ministral_3_3b`, `ministral_3_8b` | [llm/common](tiiny_example/llm/common/README.md) |
| `nemotron3_nano_4b` | [llm/nemotron_h](tiiny_example/llm/nemotron_h/README.md) |
| `gemma4_26b_a4b`, `gemma4_31b`, `gemma4_12b` | [llm/gemma4](tiiny_example/llm/gemma4/README.md) |
| `gemma4_e2b`, `gemma4_e4b` | [llm/gemma4_e](tiiny_example/llm/gemma4_e/README.md) |
| `gpt_oss_20b` | [llm/sliding_window](tiiny_example/llm/sliding_window/README.md) |
| `qwen3.5_0.8b`, `qwen3.5_2b`, `qwen3.5_4b`, `qwen3.5_9b`, `qwen3.5_27b` | [llm/qwen3_5](tiiny_example/llm/qwen3_5/README.md) |
| `qwen3.5_35b_a3b`, `qwen3.6_35b_a3b` | [llm/qwen3_5](tiiny_example/llm/qwen3_5/README.md) |
| `qwen3_vl_4b`, `qwen3_vl_8b`, `qwen3_vl_30b_a3b` | [llm/qwen3_vl](tiiny_example/llm/qwen3_vl/README.md) |
| `minicpmv4_5` | [ocr/minicpmv4_5](tiiny_example/ocr/minicpmv4_5/README.md) |
| `minicpmv4_6` | [llm/minicpmv4_6](tiiny_example/llm/minicpmv4_6/README.md) |
| `minicpm_ocr` | [ocr/minicpm_ocr](tiiny_example/ocr/minicpm_ocr/README.md) |
| `firered_ocr` | [ocr/firered_ocr](tiiny_example/ocr/firered_ocr/README.md) |
| `pp_ocrv6_medium_rec` | [ocr/pp_ocrv6](tiiny_example/ocr/pp_ocrv6/README.md) |
| `unlimited_ocr` | [ocr/unlimited_ocr](tiiny_example/ocr/unlimited_ocr/README.md) |
| `unlimited_svg` | [ocr/unlimited_svg](tiiny_example/ocr/unlimited_svg/README.md) |
| `qwen3_embedding_0.6b`, `qwen3_embedding_4b`, `qwen3_embedding_8b` | [embedding/qwen3_embedding](tiiny_example/embedding/qwen3_embedding/README.md) |
| `qwen3_reranker_0.6b`, `qwen3_reranker_4b`, `qwen3_reranker_8b` | [embedding/qwen3_reranker](tiiny_example/embedding/qwen3_reranker/README.md) |
| `nemotron_3_embed_1b`, `nemotron_3_embed_8b` | [embedding/nemotron_3_embedding](tiiny_example/embedding/nemotron_3_embedding/README.md) |
| `qwen3_vl_embedding_2b`, `qwen3_vl_embedding_8b` | [embedding/qwen3_vl_embedding](tiiny_example/embedding/qwen3_vl_embedding/README.md) |
| `qwen3_vl_reranker_2b`, `qwen3_vl_reranker_8b` | [embedding/qwen3_vl_reranker](tiiny_example/embedding/qwen3_vl_reranker/README.md) |
| `anima_2b` | [image_gen/anima](tiiny_example/image_gen/anima/README.md) |
| `ernie_image_turbo`, `ernie_image_base` | [image_gen/ernie_image](tiiny_example/image_gen/ernie_image/README.md) |
| `flux.1_dev`, `flux.1_schnell` | [image_gen/flux](tiiny_example/image_gen/flux/README.md) |
| `flux2_klein_4b`, `flux2_klein_9b` | [image_gen/flux3_klein](tiiny_example/image_gen/flux3_klein/README.md) |
| `hidream_o1_i1_dev` | [image_gen/hidream_o1_image](tiiny_example/image_gen/hidream_o1_image/README.md) |
| `krea2_turbo` | [image_gen/krea2](tiiny_example/image_gen/krea2/README.md) |
| `minimax_h3_image` | [image_gen/minimax_h3_image](tiiny_example/image_gen/minimax_h3_image/README.md) |
| `moss_image_base`, `moss_image_edit` | [image_gen/moss_image](tiiny_example/image_gen/moss_image/README.md) |
| `qwen_image_2512`, `qwen_image_edit` | [image_gen/qwenimage21](tiiny_example/image_gen/qwenimage21/README.md) |
| `sensenova_image_base` | [image_gen/sensenova](tiiny_example/image_gen/sensenova/README.md) |
| `sd3.5_medium`, `sd3.5_large`, `sd3.5_large_turbo` | [image_gen/stable_diffusion_3_5](tiiny_example/image_gen/stable_diffusion_3_5/README.md) |
| `z_image_turbo`, `z_image_base` | [image_gen/z_image_turbo](tiiny_example/image_gen/z_image_turbo/README.md) |

## Conventions

Each model package stays flat and self-contained (`model.py`, `demo.py`, `README.md`) while following a shared set of coding conventions:

- **CLI (`demo.py`)**: Plain `argparse.ArgumentParser` with consistent flags — `--model-dir` (required), `--image-path` (vision inputs), `--output` (single-file output), `--max-new-tokens` / `--temperature` / `--top-k` / `--top-p` (autoregressive generation), and `--log-level` (`DEBUG`/`INFO`/`WARNING`/`ERROR`, default `INFO`).
- **Model loading (`model.py`)**: Standalone class with `__init__(self, model_dir: str | Path, weight_manager=None) -> None`, resolving `self.model_dir = Path(model_dir).expanduser().resolve()`, defaulting to single-device `WeightManager(0)`, and logging load duration at the end of `__init__`.
- **Logging (`tiiny_example.common.logging`)**: Call `setup_logging(args.log_level)` in `demo.py` and `get_logger(__name__)` in modules. All progress, load times, and throughput stats go to `stderr`; `stdout` is reserved for clean final inference output.
- **Inference execution**: Use `@torch.inference_mode()` for PyTorch ops, validate inputs up front, and return natural domain outputs with standardized `stats` keys (`prompt_tokens`, `generated_tokens`, `prefill_seconds`, `decode_seconds`, `prefill_tps`, `decode_tps`, `total_seconds`).
