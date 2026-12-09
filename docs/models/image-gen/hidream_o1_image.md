# HiDream O1 Image Dev

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `hidream_o1_image_dev` | `HiDream-ai/HiDream-O1-Image-Dev` | `>=4.57.0` | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `denoiser` | `text_prefill` (prefix 1024) + `denoiser` (4224 tokens) | Craft | Text-conditioned RGB pixel prediction |
| `vision` | 576 patch tokens → 144 merged tokens | Craft | Reference visual features |
| `reference_denoiser` | `reference_text_prefill` (prefix 2560) + `reference_denoiser` (target 4224 / ref 10240) | Craft | Reference-conditioned target prediction |

```bash
tiiny-export --model-type hidream_o1_image_dev --model-dir /models/HiDream-O1-Image-Dev
```

## Model Module Partitioning

- **Runtime:** text embedding lookup, CPU vision patch embedding, RGB patch packing (32-pixel patches), timestep/RoPE/mask construction, padding masks, and scheduler iterations (registered FlashFlowMatch preset published in `scheduler/scheduler_config.json`; no LoRA inference).
- **Exported graphs:** pixel-flow `denoiser` / `reference_denoiser` (returning target-image predictions only, sharing one weight manifest under `weights/denoiser/`) and `vision` (independent manifest under `weights/vision/`). There is no VAE or separate text-encoder stage.
- **Copied assets:** `token_embedding.safetensors`, `vision_patch_embed.safetensors`, tokenizer files, and `scheduler/scheduler_config.json`.
- **Prefix contract:** the 1024-token nonvisual budget (`max_text_tokens`) is independent of the 2560-token padded reference prefix (`reference_prefix_capacity`, covering up to `max_reference_images = 10` reference images with `10240` reference pixel tokens).

Both Craft prefill graphs replicate the attention context before sharding the
output projection by channel. This aligns the compiled projection weights with
the windowed denoiser graphs so they can share storage.

## Notes and Limitations

- The largest image bucket is 4224 tokens (64-aligned). Image dimensions must be divisible by 32; published output sizes include 2048×2048, 2400×1792 / 1792×2400, 2528×1696 / 1696×2528, 2752×1536 / 1536×2752, and 2560×1600 / 1600×2560 alongside smaller presets.
- Craft defaults to 4-bit SSFP weights (`--int8` for 8-bit) and supports `--quant-groups` with `text_prefill`, `denoiser`, `reference_text_prefill`, `reference_denoiser`, `vision`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `hidream_o1_image/` loads checkpoint weights/configs at export time (Qwen3-VL architecture references are recorded in `llm/THIRD_PARTY_NOTICES.txt`). Consult HiDream O1 denoiser/checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
