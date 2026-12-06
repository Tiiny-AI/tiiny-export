# Anima

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `anima` | `circlestone-labs/Anima` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512 tokens | Native Craft | Text conditioning |
| `transformer` | Dynamic capacity | Native Craft | Latent denoising |
| `vae` | 512×512 pixel tile | Native Craft | Latent decoding |

```bash
tiiny-export --model-type anima --model-dir /models/diffusers-anima-base-1.0
```

## Model Module Partitioning

- **Runtime:** Qwen and T5 tokenization and embedding lookup, conditioning inputs, timestep embeddings, RoPE and attention masks, sampling (`euler_a_rf` sampler and beta sigma schedule), and VAE tile assembly.
- **Exported graphs:** `text_encoder`, `transformer` (batch 1, 16 latent channels, patch size 2), and `vae` (scale 8, decoder overlap 32 **latent units**).
- **Copied assets:** `qwen_token_embedding.safetensors`, `t5xxl_token_embedding.safetensors`, `prompt_tokenizer_qwen`, `prompt_tokenizer_t5`, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Bucket labels reflect token capacity rather than all supported aspect ratios; config publishes position extents for recommended output sizes.
- Weights default to 4-bit SSFP (`--int8` for 8-bit) and `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `anima/` loads checkpoint weights at export time; review Cosmos/Anima checkpoint license terms separately before redistributing generated packages. See the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt).
