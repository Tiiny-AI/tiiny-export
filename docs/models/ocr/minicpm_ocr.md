# MiniCPM-OCR 1.0

## Supported Model Types

| Model type | Default model | Version & backend support |
|---|---|---|
| `minicpm_ocr` | `openbmb/MiniCPM-OCR-1.0` | `transformers >= 5.21.0`; `craft` |

Defaults are declared in `specs.py`. Exported context length is `65536` (24 LLM layers); vision uses
`1024` and `2048` patch-capacity buckets (27 layers).

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | `1024`, `2048` patch capacity | Native Craft | SigLIP vision tower and 2×2 `4x` merger; `256` or `512` output rows |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | Qwen3.5 hybrid text decoder (18 Gated DeltaNet + 6 full attention) and tied LM head |
| `image_processor`, `generation` | runtime-only | Runtime | image slicing/packing and sampling/decoding |

```bash
tiiny-export --model-type minicpm_ocr --model-dir /models/MiniCPM-OCR-1.0 --max-concurrent 1 --int8
```

## Model Module Partitioning

- **Runtime**: upstream MiniCPM-OCR processor resizes and slices each image while preserving aspect
  ratio; runtime packs contiguous 2×2-window `pixel_values`
  `[1, 3, 14, capacity*14]`, nearest-bucket `position_ids` `[1, capacity]` (70×70 table), and
  additive `attention_mask` `[1, 1, 1, capacity]` (`0` visible, `finfo.min` padding), then
  concatenates only the first `grid_h * grid_w / 4` valid output rows per tile to replace
  `<|image_pad|>`. Runtime also owns embedding lookup, single-axis RoPE position IDs,
  linear-attention mask, sampling, and state/cache bookkeeping (`llm_input_order` and output-order
  fields in `config.json` bind K/V, convolution, and recurrent state tensors).
- **Exported Graph** (`native Craft`): 27-layer SigLIP vision tower with 2×2 `4x` merger
  (skips in-ViT merger) and 24-layer hybrid decoder/LM head. PP-DocLayoutV3 and full-document
  Markdown assembly are external.
- **Copied Assets**: `token_embedding.safetensors`, tokenizer/processor JSON files, chat template, and
  `generation_config.json`.

## Notes and Limitations

- Only `4x` downsampling and the 24-layer 3-linear/1-full topology are supported. Runtime selects the
  smallest patch capacity (`1024` or `2048`) per tile and must reject tiles exceeding `2048` patches.
- Default weights are 4-bit `ssfp`; `--int8` selects 8-bit for both components. `--quant-groups`
  supports `attention` and `ffn` on both components. Export uses fake calibration for weight
  quantization.
- Vision attention heads are zero-extended from 72 to 128 and FFN intermediate channels from 4304 to
  4352 at export time; the source scaling factor and output width (`[capacity/4, 1024]`) stay
  unchanged.
- Exported cache capacity is `65536` (below the source configuration's `262144` limit). Chunk longer
  prompts into 256-token right-padded prefills with actual `current_input_length`, then use the
  1-token decode graph. Prefill updates recurrent state and K/V caches in place while returning
  convolution states explicitly; decode returns both updated recurrent and convolution states
  explicitly.
- Packaging requires every declared vision and language bucket.
- See [Craft exporter guide](../../exporter/craft.md), [CLI reference](../../reference/cli.md),
  [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Native modeling is loaded from the installed Transformers package. Craft declarations follow the
OpenBMB/HuggingFace Apache-2.0 implementation, reviewed against Transformers 5.21.0 and the
[fixed upstream source](https://github.com/huggingface/transformers/blob/2df500f356fb0b1eda921500ea8db1b1eed86a5d/src/transformers/models/minicpm_ocr/modeling_minicpm_ocr.py);
the Apache-2.0 text is in the existing
[Transformers license material](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt)
and related MiniCPM-V 4.6 / Qwen3.5 attribution is in the
[LLM inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt).

The default checkpoint was reviewed at Hugging Face revision
`c5833cddb363aa62f1cb60ddde48c832e8f1a92c`. Its model card declares Apache-2.0; that snapshot has
no separate LICENSE or NOTICE file.
Source attribution and model-card declarations do not establish notice propagation in generated
runtime packages.
