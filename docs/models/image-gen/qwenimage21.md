# Qwen Image 2.1

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `qwen_image_2.1` | `Qwen/Qwen3-Image-2.1` | `>=5.0.0` | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512-token chunk; 8192-token cache | Craft | Text/visual conditioning and fused DiT text projection |
| `vision` | `64x68` (4352 patch capacity) | Craft | Visual features |
| `transformer_prefix_text` | 512 tokens | Craft | Text prefix KV |
| `transformer_prefix_image` | 4352 tokens | Craft | Reference prefix KV |
| `transformer_target_image` | Dynamic capacity | Craft | Target denoising with prefix cache |
| `vae_decoder` | 512×512 pixel tile | Craft | Latent decoding |
| `vae_encoder` | 512×512 pixel tile | Craft | Reference image encoding |

```bash
tiiny-export --model-type qwen_image_2.1 --model-dir /models/Qwen3-Image-2.1 --max-concurrent 2
```

`transformer` is a single build group publishing `transformer_prefix_text`, `transformer_prefix_image`, and `transformer_target_image` with one shared weight bundle.
The image prefix applies a channel-sharding hint to its DiT block projections so
their physical weights can share storage with the target graph. The text prefix
also uses output-channel sharding for its attention output projection. It
replicates the attention context across cores before that projection to match the
target weight layout.

## Model Module Partitioning

- **Runtime:** prompt/image conditioning assembly, scattering vision features into text slots, masks, RoPE, timestep inputs, persistent prefix KV scheduling across diffusion steps, and tiled VAE encoding/decoding (scale 16).
- **Exported graphs:** `text_encoder` (pre-final-norm states + fused `dit_txt_in` projection), `vision` (single-image patch encoder), the three DiT prefix/target graphs, `vae_decoder`, and `vae_encoder`.
- **Copied assets:** `token_embedding.safetensors`, tokenizer/processor files, and `scheduler/scheduler_config.json`.
- **DiT cache contract:** prefix graphs write into a persistent 17,024-row DiT prefix KV cache (distinct from the text encoder's 8192-token cache); `transformer_target_image` attends over `[prefix_K/V, current_target_K/V]` transiently (`KVcache.write_back=0`) without modifying prefix state.

## Notes and Limitations

- Recommended output sizes include 512×512, 480×640 / 640×480, 480×768 / 768×480, 736×416 / 416×736, 1024×1024, 960×1280 / 1280×960, 1536×960 / 960×1536, 1536×864 / 864×1536, and 2K presets (2048×2048, 2400×1792 / 1792×2400, 2560×1600 / 1600×2560, 2752×1536 / 1536×2752). Output dimensions must be multiples of 16.
- Multi-image conditioning supports up to 10 reference images within `max_condition_pixels=4×1024²` and a 4352-patch per-image `vision` capacity (`max_grid_hw=128`). Craft VAE tiles require sides divisible by 16 and latent area divisible by 64.
- Weights default to 4-bit SSFP (`--int8` selects 8-bit); attention QK/PV activations stay 8-bit. `--quant-groups` accepts `text_encoder`, `vision`, `transformer`, `vae`, `attention`, and `ffn` (shared across all three DiT components).
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `qwenimage21/` loads checkpoint weights/configs at export time. Consult the upstream Qwen-Image-2.1 checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
