# Z-Image

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `z_image` | `Tongyi-MAI/Z-Image` | No registry bound | `craft` |
| `z_image_turbo` | `Tongyi-MAI/Z-Image-Turbo` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512 tokens | Native Craft | Prompt features |
| `transformer` | Dynamic capacity | Native Craft | Latent denoising |
| `vae` | 512×512 pixel tile | Native Craft | Latent decoding |

```bash
tiiny-export --model-type z_image_turbo --model-dir /models/Z-Image-Turbo --max-concurrent 2
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, RoPE position IDs, additive masks, timestep frequency embeddings, patchification, scheduler iterations (`z_image_turbo`: `distilled: true`, `default_steps: 8`, `default_guidance_scale: 0`; `z_image`: `distilled: false`, `supports_cfg: true`, `default_steps: 50`, `default_guidance_scale: 4`, shift 6 from source `scheduler_config.json`), and tiled VAE decoding (scale 8, overlap 32 **latent units**).
- **Exported graphs:** `text_encoder`, `transformer` (image-token counts rounded to multiples of 32; Base `z_image` folds power-of-two FP16 range scaling into DiT weights, biases, and RMSNorm gamma), and `vae`.
- **Copied assets:** `token_embedding.safetensors`, tokenizer files, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Recommended output sizes include 512×512, 480×640 / 640×480, 480×720 / 720×480, 768×432 / 432×768, 768×480 / 480×768, 768×768, 1024×1024, 960×1280 / 1280×960, 960×1440 / 1440×960, 1536×864 / 864×1536, and 1536×960 / 960×1536. Output dimensions must be multiples of 16; spatial RoPE tables cover 96 latent rows and columns (1536 pixels per axis).
- Craft supports a single 512×512 VAE tile profile.
- Weights default to 4-bit SSFP (`--int8` selects 8-bit) with 8-bit QK/PV attention and `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `z_image_turbo/` loads checkpoint weights/configs at export time. Consult Z-Image checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
