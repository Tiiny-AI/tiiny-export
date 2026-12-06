# ERNIE-Image Turbo

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `ernie_image_turbo` | `baidu/ERNIE-Image-Turbo` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 256-token input, 512-token context | Native Craft | Prompt features |
| `transformer` | Dynamic capacity | Native Craft | Latent denoising |
| `vae` | 512×512 pixel tile | Native Craft | Latent decoding |

```bash
tiiny-export --model-type ernie_image_turbo --model-dir /models/ERNIE-Image-Turbo
```

## Model Module Partitioning

- **Runtime:** prompt processing, timestep and RoPE inputs, scheduler iterations (shift 4), and tiled VAE decoding.
- **Exported graphs:** `text_encoder` (256-token input within a 512-token context), `transformer`, and `vae` (scale 16, overlap 24 **latent units**).
- **Copied assets:** `token_embedding.safetensors`, tokenizer files, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Recommended output sizes include 512×512, 480×640 / 640×480, 480×720 / 720×480, 768×432 / 432×768, 768×480 / 480×768, 768×768, 1024×1024, 960×1280 / 1280×960, 960×1440 / 1440×960, 1536×864 / 864×1536, and 1536×960 / 960×1536. Output dimensions must be multiples of 16; runtime selects the graph by token capacity and supplies the image grid, padding masks, and position inputs.
- Weights default to 4-bit SSFP (`--int8` for 8-bit) and `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `ernie_image/` loads checkpoint weights/configs at export time. Consult the upstream ERNIE-Image checkpoint license and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
