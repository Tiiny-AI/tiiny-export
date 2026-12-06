# Unlimited-OCR

## Supported Model Types

| Model type | Default model | Version & backend support |
|---|---|---|
| `unlimited_ocr` | `PaddlePaddle/Unlimited-OCR` | no `transformers` version bound; native Craft (`sam_encoder`, `clip_projector`, `text_encoder`) |

Defaults are declared in `specs.py`. Context length is `3072` (12 DeepSeek-V2 MoE layers); vision
exports native Craft profiles for global `1024` and local `640` image sizes.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `sam_encoder` | `1024`, `640` | Craft | `1024x1024` / `640x640` RGB image in, `[1, 1024, image_size/64, image_size/64]` SAM features out |
| `clip_projector` | `1024`, `640` | Craft | SAM features in, projected `image_embeds` `[1, grid*grid, 1280]` out for `16x16` (`1024`) and `10x10` (`640`) grids |
| `text_encoder` | prefill `256`, decode `1` | Craft | 12-layer MoE text decoder; token embeddings, external RoPE `cos`/`sin`, additive sliding-window mask, and KV state in, logits out |

```bash
tiiny-export --model-type unlimited_ocr --model-dir <path-to-hf-model> --output-name unlimited-ocr-runtime
```

## Model Module Partitioning

- **Runtime**: global `1024` resize and local `640` crop/resize, prompt and vision-token assembly
  (splicing `image_newline` / `view_seperator` from `vision_tokens.safetensors`), token embedding
  lookup and `pad_token_id` padding, FP16 additive sliding-window `attention_mask`
  (`[1, 1, input_sequence_length, 3072]`, `0` visible / FP16 min or large negative masked),
  FP32-computed then FP16-cast `rope_cos`/`rope_sin` from `rope_parameters.safetensors` (`inv_freq`,
  `position_scale`, `attention_scale`), sampling, and KV cache bookkeeping including `128`-token
  sliding-window prefix compaction at capacity.
- **Native Craft Components**: `sam_encoder` (SAM ViT-B at `1024` and `640`), `clip_projector`
  (24-layer CLIP-L-14-224 + linear projector at `1024` and `640`), and `text_encoder` (12-layer
  DeepSeek-V2 MoE decoder, 10 Q/KV heads, `text_abi_version: 2`, last-position gather via
  `current_input_length`).
- **Copied Assets**: `token_embedding.safetensors`, tokenizer directory, `vision_tokens.safetensors`,
  and `rope_parameters.safetensors`.

## Notes and Limitations

- `sam_encoder` and `clip_projector` default to FP16 weights (`--int8` enables SSFP8 for vision
  linear layers); `text_encoder` defaults to 4-bit SSFP (`--int8` selects 8-bit) with `--quant-groups`
  supporting `attention`, `ffn` (or `mlp`), and `moe`.
- `clip_projector` requires a linear projector (`input_dim=2048`, `n_embed=1280`) and materializes
  separate Craft graph profiles for `1024` (`16x16`) and `640` (`10x10`) sharing one weight package.
- Text cache capacity is `3072` with a `128`-token sliding window; `past_seq_length` controls only
  physical KV writes while runtime supplies absolute-position `rope_cos`/`rope_sin`
  (`text_abi_version: 2`, half-rotate layout, full 128-wide head). Long text requests exceeding
  reserved window + prefix capacity fail before prefill.
- Packaged LLM profiles always return one token's logits (`keep_all_logits: false`).
- See [Craft exporter guide](../../exporter/craft.md), [CLI reference](../../reference/cli.md),
  [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Tiiny Export's original Craft exporter code under `tiiny_export/exporters/ocr/unlimited_ocr/` is
licensed under [Apache-2.0](../../../LICENSE).
See the [OCR attribution inventory](../../../tiiny_export/exporters/ocr/THIRD_PARTY_NOTICES.txt);
upstream `PaddlePaddle/Unlimited-OCR` checkpoint terms remain separate.
