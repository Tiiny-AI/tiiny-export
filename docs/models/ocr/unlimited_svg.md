# Unlimited-SVG

## Supported Model Types

| Model type | Default model | Context / buckets | Text layers |
|---|---|---|---:|
| `unlimited_svg` | `baidu/Unlimited-SVG` | 32768; vision 2048; text prefill 256 / decode 1 | 12 |

The registry sets no `transformers` version bound. Defaults are declared in `tiiny_export/exporters/ocr/unlimited_svg/specs.py`.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `sam_encoder` | `2048` | Craft | `2048x2048` RGB image in, `[1, 1024, 32, 32]` SAM features out |
| `clip_projector` | `2048` | Craft | SAM features in, `[1, 1024, 1280]` projected vision embeddings out |
| `text_encoder` | `256`, `1` | Craft | autoregressive SVG decoding; token embeddings and lengths in, last-token logits out |

```bash
tiiny-export --model-type unlimited_svg --model-dir <path-to-hf-model> --output-name unlimited-svg-runtime
```

## Model Module Partitioning

- Runtime: image resizing/padding to `2048x2048` without cropping, prompt and vision-token assembly (`image_newline` / `view_seperator`), embedding lookup, bucket padding, and sampling.
- Native Craft components: `sam_encoder` (SAM ViT-B with window and chunked global attention), `clip_projector` (24-layer CLIP-L-14-224 + linear projector), and `text_encoder` (12-layer DeepSeek-V2 MoE full-context causal decoder with internal RoPE table).
- Package assets: `token_embedding.safetensors`, `vision_tokens.safetensors`, tokenizer files, and per-component weight packages / port metadata.

## Notes and Limitations

- `sam_encoder` and `clip_projector` default to FP16 weights (`--int8` enables SSFP8 for vision linear layers); `text_encoder` defaults to SSFP4 (`--int8` selects SSFP8, with `attention`, `ffn`/`mlp`, and `moe` quant groups) and HMFP8 KV caches.
- `text_encoder` uses full-context causal `FlashAttention` (`context_length=32768`) without sliding-window attention and embeds its `32768x128` half-rotate RoPE cos/sin table as a derived constant sliced by `past_seq_length`.
- `sam_encoder` pre-interpolates `pos_embed` and `rel_pos_h`/`rel_pos_w` tables offline in `UnlimitedSVGWeightResolver` and chunks global attention over query rows and heads to bound intermediate attention buffers at `2048x2048`.
- `config.json` in upstream checkpoints sets `v_head_dim: 0` with `use_mla: false`; `UnlimitedSVGTextConfig` falls back to `hidden_size // num_attention_heads = 128`.

## License and Attribution

Tiiny Export's original Craft exporter code under `tiiny_export/exporters/ocr/unlimited_svg/` is licensed under [Apache-2.0](../../../LICENSE). See the [OCR attribution inventory](../../../tiiny_export/exporters/ocr/THIRD_PARTY_NOTICES.txt). Upstream `baidu/Unlimited-SVG` checkpoints remain external and are governed by their own model-card license terms.
