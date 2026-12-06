# FLUX 3 Image Klein

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `flux.3_image_klein` | `black-forest-labs/flux-3-image-klein` | `>=4.57.0` | `craft` |

Requires the original root BF16 package (`config.json`, `model.safetensors`, `ae.safetensors`, `text_encoder/`). FP8/NVFP4 packages and undistilled Base checkpoints are not accepted.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 1024 tokens, one shot | Craft | Qwen3-VL layers 1–32; eight hidden-state taps and fused scaled text projection |
| `transformer_image_stream` | Dynamic capacity | Craft | Target image stream through five per-mode blocks |
| `transformer_reference_stream` | Dynamic capacity | Craft | Single/multiple reference conditioning |
| `transformer_text_stream` | Dynamic capacity | Craft | Projected text stream through five per-mode blocks |
| `transformer_joint` | Dynamic capacity | Craft | 28 shared single-stream blocks over concatenated modalities |
| `transformer_output` | Dynamic capacity | Craft | Final modulated head to velocity |
| `vae_decoder` | Full frames: 256×256 / 320×320 / 512×512 / 768×768 | Craft | Normalized packed latents to RGB |
| `vae_encoder` | Full frames: 256×256 / 320×320 / 512×512 / 768×768 | Craft | Reference RGB to normalized packed latents |
| `runtime` | — | Runtime | Host ABI and callback sampler |

```bash
tiiny-export --model-type flux.3_image_klein \
  --model-dir /models/flux-3-image-klein --max-concurrent 1
```

## Model Module Partitioning

- **Runtime:** tokenization and scene-caption preparation, image preprocessing, reference ordering, padding, additive attention masks (`0` / `-65504`), image/reference position IDs, text-encoder cos/sin RoPE, random noise, and the 16-step flow-map loop (`alpha=6.93`, no CFG, FP32 accumulated latent state, three 256-wide frequency rows for current time, zero, and target time).
- **Exported graphs:** `text_encoder` (extracting hidden states 4/8/12/16/20/24/28/32 before final RMSNorm with fused scaled projection to 3072 width), five DiT stages (no persistent prefix KV cache; transformer buckets share one extracted weight package), and full-frame `vae_encoder` / `vae_decoder`.
- **Copied assets:** FP16 token embedding table, tokenizer/processor files, source config, and checkpoint license.
- **DiT scaling and RoPE contract:** DiT residual streams are scaled internally by 1/256 (with input/output projections and LayerNorm epsilon scaled accordingly; text projection scaling is fused in `text_encoder`). DiT RoPE uses precomputed 128-channel half-rotate tables indexed by INT32 `image_position_ids[3, N]` and `reference_position_ids[3, R]` (`row`, `col`, `ref_code` 0 for target/padding and 1–10 for references, with row/col < 256).

## Notes and Limitations

- VAE graphs are fixed full-frame profiles rather than tiled or arbitrary-resolution; resize or crop references to an encoder profile. Craft dynamic capacity covers up to ten 1024² references and 4K target presets.
- The text graph supports up to 1024 tokens including chat template (80-token padding capped at 1024) with no text KV cache; overlong captions are rejected rather than truncated.
- No prompt upsampler weights are bundled; supply a full scene caption or run an external upsampler separately.
- Weights default to 4-bit (`--int8` selects 8-bit). `--quant-groups` accepts `text_encoder`, `transformer`, `transformer_image_stream`, `transformer_reference_stream`, `transformer_text_stream`, `transformer_joint`, `transformer_output`, `vae`, `vae_decoder`, `vae_encoder`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft adaptations are licensed under [Apache-2.0](../../../LICENSE). Upstream FLUX.3 Klein architecture references derive from `black-forest-labs/flux-3-image-klein` commit `bbfe317dd81c825c30d76090a67d3d0db51da3cc` under Apache-2.0; see the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt). Checkpoint redistribution terms remain separate from this source license.
