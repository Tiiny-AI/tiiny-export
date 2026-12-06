# Krea2 Turbo

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `krea2_turbo` | `krea/Krea-2-Turbo` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512 tokens | Native Craft | Selected intermediate text features |
| `transformer` | Dynamic capacity | Native Craft | Distilled latent denoising |
| `vae` | 512×512 pixel tile | Native Craft | Latent decoding |

```bash
tiiny-export --model-type krea2_turbo --model-dir /models/Krea-2-Turbo
```

## Model Module Partitioning

- **Runtime:** prompt embedding lookup, timestep embeddings, RoPE and masks, scheduler iterations (distilled; registered fixed dynamic mu 1.15 unless overridden), and VAE tiling.
- **Exported graphs:** `text_encoder` (extracting 12 selected layers `(2, 5, ..., 35)` into `[1, 512, 12, 2560]` transformer conditioning), `transformer`, and single-frame `vae` (decoder overlap 32 **latent units**).
- **Copied assets:** `token_embedding.safetensors`, tokenizer files, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Recommended output sizes include 512×512, 480×640 / 640×480, 480×720 / 720×480, 768×432 / 432×768, 768×512 / 512×768, 768×768, 1024×1024, 960×1280 / 1280×960, 960×1440 / 1440×960, 1536×864 / 864×1536, and 1536×960 / 960×1536. Output dimensions must be multiples of 16; runtime selects the graph by token capacity and supplies the image grid, padding masks, and position inputs.
- Weights default to 4-bit (`--int8` selects 8-bit). `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `krea2/` loads checkpoint weights/configs from installed Diffusers/Transformers at export time. Consult Krea2 checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
