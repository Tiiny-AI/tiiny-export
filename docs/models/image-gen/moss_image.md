# MOSS Image Base / SFT

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `moss_image_base` | `OpenMOSS-Team/MOSS-Image-Base` | `>=5.12.1` | `craft` |
| `moss_image_sft` | `OpenMOSS-Team/MOSS-Image-SFT` | `>=5.12.1` | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | Fixed 1024 tokens, zeroed state inputs | Native Craft | Qwen3.5 prompt features + text projection |
| `transformer` | Dynamic capacity | Native Craft | Image projection + positive velocity |
| `transformer_uncond` | Dynamic capacity; main block 22 skipped | Native Craft | Image projection + negative velocity |
| `vae` | 256, 512 square pixel tiles | Native Craft | Packed latents to RGB |

```bash
tiiny-export --model-type moss_image_sft --model-dir /models/MOSS-Image-SFT
```

Omit `--model-dir` to load the registered Hugging Face checkpoint. See the [output sizes table](#output-sizes) for the 14 supported image sizes.

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, additive padding masks, integer `position_ids [L, 4]` in `(r, f, h, w)` order, 256-wide timestep cos/sin features, valid-token assembly, CFG/Euler sampling, and tiled VAE blending.
- **Exported graphs:** `text_encoder` (1024-token prefill with 24 independent recurrent state inputs `past_recurrent_state_0..23` zeroed before every prompt per `text_encoder.recurrent_state_init="zeros"`, outputting `[1, 1024, 3072]` projected text tokens), `transformer` / `transformer_uncond` (`dit.layout="image_text_tokens"`), and `vae` (`vae.mode="tiled"`).
- **Copied assets:** `token_embedding.safetensors` (FP16 `weight`), `text_config.json`, tokenizer files, and checkpoint `LICENSE` (no `time_embedding` asset since the timestep MLP runs inside DiT).
- **DiT input and RoPE contract:** DiT consumes `image_latents [1, L, 128]` (zero-padded from `[1, 128, H, W]` via `flatten(2).transpose(1, 2)`), `text_tokens [1, L, 3072]` (zero on image/padding rows), `image_mask [1, L, 1]`, and `position_ids [L, 4]` (`r=0`, `f=text_length`, `h=2*h-(H-1)+(max_h-1)`, `w=2*w-(W-1)+(max_w-1)` for image tokens; `r=0, f=index, h=max_h-1, w=max_w-1` for text tokens, where `max_h` / `max_w` = `max(image_side)/16`, 96 for default sizes).

## Notes and Limitations

- Image tokens equal `(width / 16) * (height / 16)`; both pixel dimensions must be multiples of 16 and listed in `## Output Sizes`. Prompts are padded or truncated to 1024 tokens, and unused DiT capacity is masked with additive `-inf`.
- VAE tiles are square multiples of 64 pixels with 25% default overlap in pixel units; per-tile GroupNorm can differ from full-frame decoding.
- Weights default to 4-bit SSFP (`--int8` for 8-bit) and `--quant-groups` accepts `text_encoder`, `transformer`, `vae`, `attention`, and `ffn`.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## Output Sizes

Dimensions are width × height in pixels; both must be multiples of 16.

| Ratio | 512 tier | 1K tier |
|---|---|---|
| 1:1 | 512×512 | 1024×1024 |
| 3:4 | 480×640 | 960×1280 |
| 4:3 | 640×480 | 1280×960 |
| 6:5 | 768×640 | — |
| 5:6 | 640×768 | — |
| 16:9 | 736×416 | 1536×864 |
| 9:16 | 416×736 | 864×1536 |
| 8:5 | — | 1536×960 |
| 5:8 | — | 960×1536 |

## License and Attribution

Tiiny Export's original exporter and Craft adaptations are licensed under [Apache-2.0](../../../LICENSE). Upstream MOSS-Image pipeline references derive from [OpenMOSS-Team/MOSS-Image-SFT at f972bd4](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9/pipeline_moss_image.py) (Apache-2.0); see the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt). Checkpoint weights remain external; their Base and SFT model cards declare Apache-2.0.
