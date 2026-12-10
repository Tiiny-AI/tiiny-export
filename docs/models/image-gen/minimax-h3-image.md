# MiniMax-H3-Image

## Supported Model Types

| Model type | Default checkpoint | Requirements | Backends |
|---|---|---|---|
| `minimax_h3_image` | `MiniMaxAI/MiniMax-H3-Image-Diffusers` | Transformers `>=5.16.1`; Diffusers rev `f598e6e6a99528858b962c1399c45b59a6c25484` (`MiniMaxH3ImageTransformer2DModel`) | `craft` |

Use the converted Diffusers root containing `transformer/`, `vae/`, `text_encoder/`, `tokenizer/`, `processor/`, `pdd_config.json`, `pdd_fused_heads.safetensors`, and `model_index.json` (directories containing `transformer_diffusers/` and `vae_diffusers/` alongside raw `transformer/` and `vae/` are also detected automatically). Assemble and convert raw weights with:

```bash
python -m tiiny_export.exporters.image_gen.minimax_h3_image.native.build_diffusers_model \
  --image-model-dir <raw-dir> --text-encoder-dir <text-encoder-dir> --output-dir <diffusers-dir>
```

Pass `--copy-text-encoder` to copy instead of symlinking the shared Qwen3-VL text encoder.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | 6,144 patches | Craft | Reference-image features and DeepStack outputs |
| `text_encoder` | 24,576 tokens | Craft | Qwen3-VL text tower, projection, and two refiner layers |
| `image_projection` | 1,024-token tile | Craft | Project image latent patches |
| `denoiser` | 32,768 / 65,536 tokens | Craft | 50 DiT layers and 6 PDD output heads |
| `vae_encode` | 256-pixel tile | Craft | Reference-image posterior moments |
| `vae_decode` | 256-pixel tile | Craft | Decode image latent windows |

```bash
tiiny-export --model-type minimax_h3_image --model-dir /models/MiniMax-H3-Image-Diffusers --max-concurrent 1
```

## Model Module Partitioning

- **Runtime:** constructs packed text/reference/target sequences, timestep features, identity-extended RoPE tables, six-column AdaLN selectors, and additive attention masks; selects the token bucket and PDD head; runs the sampling schedule; and stitches 256-pixel VAE tiles.
- **Exported graphs:** `vision_encoder`, `text_encoder`, `image_projection`, `denoiser` (50 DiT layers + 6 PDD heads; Craft packs K/V as G32E8 HMFP8 at QKV output and executes 512-token windowed PostAttention), `vae_encode`, and `vae_decode`.
- **Copied assets:** tokenizer and processor files, `pdd_config.json`, `pdd_fused_heads.safetensors`, token embeddings, and source configs.
- **Scaling and RoPE contract:** input/output residual scaling is internal at `1/1024`. Partial RoPE rotates 96 of 128 head channels through checkpoint-side channel permutations; runtime supplies matching identity-extended RoPE tables. Both timestep slots, all six selector columns, and all six PDD outputs are active.

## Notes and Limitations

- Craft uses `32768` and `65536` dynamic DiT token capacities (covering up to 16 reference images with max edge 1536 and up to 16,512 target tokens). Does not use sparse-router protocols.
- Weights default to 4-bit SSFP (`--int8` selects 8-bit), with `text_encoder`, text `refiner`, and `sensitive` DiT operations defaulting to 8-bit SSFP. `--quant-groups` accepts `vision_encoder`, `text_encoder`, `refiner`, `image_projection`, `denoiser`, `sensitive`, `vae`, `vae_encode`, `vae_decode`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `minimax_h3_image/` loads checkpoint weights/configs at export time. Consult MiniMax-H3 Image checkpoint redistribution terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
