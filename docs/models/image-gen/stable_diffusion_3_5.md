# Stable Diffusion 3.5 Large

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `stable_diffusion_3_5_large` | `stabilityai/stable-diffusion-3.5-large` | No registry bound | `craft` |
| `stable_diffusion_3_5_large_turbo` | `stabilityai/stable-diffusion-3.5-large-turbo` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `clip_l` | 77 tokens | Native Craft | CLIP-L text features |
| `clip_g` | 77 tokens | Native Craft | CLIP-G text features |
| `t5` | 256 tokens | Native Craft | T5 text features |
| `transformer` | Dynamic capacity (333 conditioning tokens) | Native Craft | Joint latent/text denoising |
| `vae` | 512×512, 768×768 pixel tiles | Native Craft | Latent decoding |

```bash
tiiny-export --model-type stable_diffusion_3_5_large --model-dir /models/SD3.5-Large
```

## Model Module Partitioning

- **Runtime:** tokenization with three tokenizers, CLIP EOS pooling inputs, combining CLIP/T5 conditioning (333 tokens), selecting learned position embeddings, timestep inputs, FlowMatch Euler scheduler iterations (`cfg_batch_mode=sequential`), and tiled VAE decoding.
- **Exported graphs:** `clip_l`, `clip_g`, `t5`, `transformer` (16 latent channels, patch size 2), and `vae` (scale 8, decoder overlap 16/24 **latent units** for 512/768-pixel tiles).
- **Copied assets:** `clip_l_token_embedding.safetensors`, `clip_g_token_embedding.safetensors`, `t5_token_embedding.safetensors`, `transformer_position_embedding.safetensors`, `tokenizer`, `tokenizer_2`, `tokenizer_3`, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Recommended output sizes include 512×512, 480×640 / 640×480, 480×720 / 720×480, 768×432 / 432×768, 768×480 / 480×768, 768×768, 1024×1024, 960×1280 / 1280×960, 960×1440 / 1440×960, 1536×864 / 864×1536, and 1536×960 / 960×1536. Output dimensions must be multiples of 16; preserve latent shift/scaling factors and learned position limits from `config.json`.
- Weights default to 4-bit SSFP (`--int8` selects 8-bit) and `--quant-groups` accepts `clip_l`, `clip_g`, `t5`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `stable_diffusion_3_5/` loads components from installed Diffusers/Transformers. Upstream Stable Diffusion 3.5 checkpoint terms apply separately; see the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt).
