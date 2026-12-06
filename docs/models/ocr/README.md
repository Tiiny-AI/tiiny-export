# VLM and OCR Families

Use the family pages below for stages, buckets, export commands and runtime contracts. Exporter paths follow the
source layout: MiniCPM-V, Qwen3-VL and Qwen3.5 are under `llm/`.

| Family page | Model types | Exporter module | Backends | Focus |
|---|---|---|---|---|
| [FireRed-OCR](firered_ocr.md) | `firered_ocr` | `ocr.firered_ocr` | `craft` | vision tower + Qwen3-VL text decoder; `transformers >= 4.57.6` |
| [MiniCPM-OCR 1.0](minicpm_ocr.md) | `minicpm_ocr` | `ocr.minicpm_ocr` | `craft` | SigLIP 4x vision + hybrid Qwen3.5 recognition decoder; `transformers >= 5.21.0` |
| [MiniCPM-V 4.5](../llm/minicpmv4_5.md) | `minicpmv4_5` | `llm.minicpmv4_5` | `craft` | SigLIP tiles + resampler + Qwen3 text decoder; `transformers >= 5.0.0` |
| [PP-OCRv6 Recognition](pp_ocrv6.md) | `pp_ocrv6_medium_rec` | `ocr.pp_ocrv6` | `craft` | PaddlePaddle PPLCNetV4 + SVTR recognizer, ten width buckets |
| [Unlimited-OCR](unlimited_ocr.md) | `unlimited_ocr` | `ocr.unlimited_ocr` | `craft` | 1024/640 SAM/CLIP vision path + DeepSeek-V2 MoE text decoder |
| [Unlimited-SVG](unlimited_svg.md) | `unlimited_svg` | `ocr.unlimited_svg` | `craft` | 2048x2048 SAM/CLIP vision path + DeepSeek-V2 MoE SVG decoder |
| [Qwen3-VL](../llm/qwen3-vl.md), [Qwen3 MoE-VL](../llm/qwen3_moe_vl.md) | `qwen3_vl_4b`, `qwen3_vl_8b`, `qwen3_vl_30b_a3b` | `llm.qwen3_vl`, `llm.qwen3_moe_vl` | `craft` | documented in the LLM group; the MoE type requires `transformers >= 5.16.1` |
| [Qwen3.5](../llm/qwen3_5.md) | `qwen3_5_0.8b`, `qwen3_5_2b`, `qwen3_5_4b`, `qwen3_5_9b`, `qwen3_5_27b` | `llm.qwen3_5` | `craft` | vision tower + hybrid full/linear-attention text decoder; `transformers >= 5.0.0` |

Most families export vision and an autoregressive text decoder. PP-OCRv6 exports a single text-line recognizer with
runtime CTC decoding.

Start with [Getting Started](../../getting-started.md). Shared options go before subcommands, and their effect is
family-specific; see [CLI Reference](../../reference/cli.md). For text inputs and padding, see the
[shared LLM ABI](../common/llm-abi.md); for position layouts, see [RoPE conventions](../common/rope.md).

`registry.py` defines version bounds, `specs.py` defines buckets and components, and `config_builder.py` defines the runtime
contract. Validate vision, prefill and decode separately, including padding and image/tile boundaries.
