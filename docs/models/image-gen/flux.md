# FLUX.2 Klein

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `flux.2_klein_4b` | `black-forest-labs/FLUX.2-klein-4B` | No registry bound | `craft` |
| `flux.2_klein_9b` | `black-forest-labs/FLUX.2-klein-9B` | No registry bound | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512 tokens | Native Craft | Prompt features |
| `transformer` | Dynamic capacity | Native Craft | Shared text/image-conditioned denoising |
| `vae` | 512×512, 768×768 pixel tiles | Native Craft | Latent decoding |
| `vae_encoder` | 512×512, 768×768 pixel tiles | Native Craft | Reference image encoding |

```bash
tiiny-export --model-type flux.2_klein_4b --model-dir /models/FLUX.2-klein-4B
```

## Model Module Partitioning

- **Runtime:** tokenization, positions and RoPE, timestep embeddings, scheduler iterations, target/reference token concatenation and padding, and VAE tile assembly.
- **Exported graphs:** `text_encoder`, unified `transformer` (`transformer_input_layout=target_reference_packed` with packed `latent` / `latent_ids` inputs returning full-capacity predictions; runtime updates only target tokens), `vae`, and `vae_encoder`.
- **Copied assets:** `token_embedding.safetensors`, tokenizer files, and `scheduler/scheduler_config.json`.

## Notes and Limitations

- Pure text-to-image and reference-image generation share the `transformer` buckets; each image contributes `(width // 16) * (height // 16)` tokens. Reference dimensions are independent of output dimensions, both spatial grids must fit published position extents, and RoPE tables support one reference image (time ID 10).
- VAE overlap is measured in **packed latent units**: 12/16 for the 4B model and 8/12 for the 9B model at 512/768-pixel tiles; respect encoder and decoder tiling metadata separately.
- Weights default to 4-bit SSFP (`--int8` for 8-bit) and `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `vae_encoder`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `flux/` loads checkpoint weights/configs at export time. Consult the upstream FLUX.2 Klein checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
