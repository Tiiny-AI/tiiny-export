# TiinyExample

Terminal demos for `tiiny_export` runtime packages. Supports **LLM, JEV, OCR, embedding/reranker, image generation, TTS, and ASR** models.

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

Use a model package exported with the matching version of `tiiny_export`. The examples call
the [declared graph ports](docs/architecture.md#text-graph-inputs) directly. Re-export older
packages if their port names or input sets differ.

Open a model's `model.py` to follow its graph calls. The [architecture guide](docs/architecture.md)
traces a request from the CLI through prefill and decode, explains how to read the exported
package and describes tensor ownership, cache bindings and cleanup.

```python
from tiiny_example.llm.common.model import LLMModel

with LLMModel(model_dir) as model:
    text, stats = model.generate("Introduce yourself.", max_new_tokens=32)
```

Image schedulers accept Diffusers configurations with `_class_name` and version 1 dynamic Euler configurations with `sampler` and `schedule`. Krea 2 reads `schedule.shift_mu` when supplied. Older Qwen3 embedding packages without `normalize` default to normalized vectors. Call `encode(..., normalize=False)` for raw vectors.

## CPU checks

From this package directory, run the following commands with the core dependencies installed. These tests use simulated device sessions and require no model weights.

```bash
python -m unittest discover -s tests
ruff check tiiny_example tests
ruff format --check tiiny_example tests
```

For hardware verification, compare the same package, prompt, seed and bucket before and after a change. Check generated token IDs or output tensors and repeat requests on the same model instance. See the [native runtime](../tiiny_runtime/README.md) for device requirements.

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
| `qwen3.5_0.8b`, `qwen3.5_2b`, `qwen3.5_4b`, `qwen3.5_9b`, `qwen3_5_9b_mtp`, `qwen3.5_27b` | [llm/qwen3_5](tiiny_example/llm/qwen3_5/README.md) |
| `qwen3.5_35b_a3b`, `qwen3.6_35b_a3b` | [llm/qwen3_5](tiiny_example/llm/qwen3_5/README.md) |
| `qwen3_vl_4b`, `qwen3_vl_8b`, `qwen3_vl_30b_a3b` | [llm/qwen3_vl](tiiny_example/llm/qwen3_vl/README.md) |
| `minicpmv4_5` | [ocr/minicpmv4_5](tiiny_example/ocr/minicpmv4_5/README.md) |
| `minicpmv4_6` | [llm/minicpmv4_6](tiiny_example/llm/minicpmv4_6/README.md) |
| `d3` | [jev/d3](tiiny_example/jev/d3/README.md) |
| `knowline_0.8b_gen1`, `knowline_2b_gen1`, `knowline_4b_gen1`, `knowline_4b_gen2`, `knowline_4b_gen3`, `knowline_4b_gen4`, `knowline_4b_gen5`, `knowline_4b_gen5_5`, `knowline_9b_gen1`, `knowline_9b_gen2` | [jev/knowline_qwen3_5](tiiny_example/jev/knowline_qwen3_5/README.md) |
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
| `fish_drama3` | [tts/fish_drama3](tiiny_example/tts/fish_drama3/README.md) |
| `omnivoice` | [tts/omnivoice](tiiny_example/tts/omnivoice/README.md) |
| `qwen3_tts_0.6b_base`, `qwen3_tts_1.7b_base`, `qwen3_tts_1.7b_voice_design`, `qwen3_tts_0.6b_custom_voice`, `qwen3_tts_1.7b_custom_voice` | [tts/qwen3_tts](tiiny_example/tts/qwen3_tts/README.md) |
| `cosyvoice3_0.5b_rl` | [tts/cosyvoice3](tiiny_example/tts/cosyvoice3/README.md) |
| `vibevoice_1.5b` | [tts/vibevoice](tiiny_example/tts/vibevoice/README.md) |
| `vibevoice_realtime_0.5b` | [tts/vibevoice_realtime](tiiny_example/tts/vibevoice_realtime/README.md) |
| `voxcpm2` | [tts/voxcpm2](tiiny_example/tts/voxcpm2/README.md) |
| `qwen3_asr_0.6b`, `qwen3_asr_1.7b`, `qwen3_forcedaligner_0.6b` | [asr/qwen3_asr](tiiny_example/asr/qwen3_asr/README.md) |
| `whisper_large_v3_turbo` | [asr/whisper](tiiny_example/asr/whisper/README.md) |
| `funasr_nano`, `funasr_nano_mlt` | [asr/funasr_nano](tiiny_example/asr/funasr_nano/README.md) |
| `parakeet_tdt_0.6b_v3` | [asr/parakeet_tdt](tiiny_example/asr/parakeet_tdt/README.md) |
| `moss_transcribe_diarize` | [asr/moss_transcribe_diarize](tiiny_example/asr/moss_transcribe_diarize/README.md) |
| `nemotron3_5_transcribe_30b_a4b` | [asr/nemotron3_5_transcribe](tiiny_example/asr/nemotron3_5_transcribe/README.md) |

## Conventions

Follow the [code style guide](docs/code-style.md) when adding or reviewing a model. Keep the
input tensors, named graph call and output handling together in `model.py`. See the
[mask examples](docs/code-style.md#choose-the-mask-from-the-computation) for the distinction
between length ports, multiplicative token masks and additive attention masks.
