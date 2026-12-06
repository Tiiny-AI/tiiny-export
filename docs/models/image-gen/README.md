# Image Generation

This index covers image generation families with exporter source present in this checkout.

| Family | Registered model types | Backends |
|---|---|---|
| [MOSS Image Base / SFT](moss_image.md) | `moss_image_base`, `moss_image_sft` | `craft` |
| [MiniMax-H3 Image](minimax-h3-image.md) | `minimax_h3_image` | `craft` |
| [FLUX.2 Klein](flux.md) | `flux.2_klein_4b`, `flux.2_klein_9b` | `craft` |
| [FLUX 3 Image Klein](flux3_klein.md) | `flux.3_image_klein` | `craft` |
| [Z-Image Turbo](z_image_turbo.md) | `z_image`, `z_image_turbo` | `craft` |
| [Anima](anima.md) | `anima` | `craft` |
| [ERNIE-Image Turbo](ernie_image.md) | `ernie_image_turbo` | `craft` |
| [Stable Diffusion 3.5 Large](stable_diffusion_3_5.md) | `stable_diffusion_3_5_large`, `stable_diffusion_3_5_large_turbo` | `craft` |
| [Krea2 Turbo](krea2.md) | `krea2_turbo` | `craft` |
| [HiDream O1 Image Dev](hidream_o1_image.md) | `hidream_o1_image_dev` | `craft` |
| [SenseNova U1 / U1.5](sensenova.md) | `sensenova_u1_8b_mot_infographic`, `sensenova_u1_5_8b_mot_sft` | `craft` |
| [Qwen Image 2.1](qwenimage21.md) | `qwen_image_2.1` | `craft` |

Source availability does not guarantee export success or runtime quality on untested checkpoints. Model types, backend support, and Transformers bounds come from the [registry](../../../tiiny_export/exporters/registry.py); stage topology and runtime contracts come from each family's specs and config builder.

## Shared Export Conventions

Family pages list actual component stage names. Native Craft components compile to HMM; CPU ONNX components remain ONNX. Tokenizers, embeddings and scheduler metadata are package assets rather than component stages.

A transformer bucket may express token capacity, while a VAE bucket describes a tile. Neither automatically defines the requested output resolution. Use the family's published resolution, position, mask and tiling constraints. Overlap units also differ: FLUX uses packed latent units, while several other VAE families use latent units.

Runtime owns tokenization, random sampling, scheduler iterations, input masks/positions, cache bookkeeping and tile assembly. Exported graphs perform the declared static computation. HiDream and SenseNova predict RGB pixels without a VAE; Qwen Image 2.1 separates cached conditioning from target denoising.

Use the [CLI reference](../../reference/cli.md) for common options and stage reruns. Put shared options before the subcommand. Quantization behavior is family-specific: `--int8` and `--quant-groups` do not have identical effects across these exporters.

Packaging requires a complete `artifacts.json`, compiled HMMs and the family's runtime assets. For changes, compare source/native computation and exported Craft graphs across affected buckets, cache offsets and first/last tile boundaries. Preserve the failing command, model type, manifest and package logs when diagnosing a failure; see [troubleshooting](../../troubleshooting.md).

## Runtime Config Contract

Graph paths use `text_encoder_hmm_path` at the root and `hmm_path` within components or buckets. Flat text configs distinguish `max_text_tokens` (logical prompt budget), `text_prefill_length` (static chunk), and `text_cache_capacity` (physical cache); Qwen's 512-token field is a chunk. SenseNova retains nested independent text and thinking budgets, and only publishes resolutions divisible by 32. Anima retains `t5_max_text_tokens` for T5 conditioning.

Timestep frequency metadata uses `timestep_embedding`, `embedding_dim`, `cosine_first`, and `frequency_shift`. Standard DiT graph arrays use `transformer_buckets`; cache-based models retain their domain-specific topology. Tile configs publish pixel dimensions and explicit overlap units; runtime derives latent dimensions from VAE scale, with another factor of two for FLUX packed latents. SD3.5 conditioning lengths come from text encoder metadata and patch dimensions from transformer channels/patch size.

These metadata-only migrations require regenerating config with manifest-based `package` for existing compiled artifacts and the matching runtime. Do not add old-field aliases or hand-edit generated manifests.

Image exporters package registered developer-owned checkpoints. Z-Image, FLUX, SD3.5, ERNIE, Krea, Anima and Qwen copy source `scheduler/scheduler_config.json` unchanged; runtime config builders do not duplicate or overwrite it. SenseNova and HiDream retain registered scheduler presets because their source packages do not provide this component. The effective scheduler lives only in `scheduler/scheduler_config.json`. Root `config.json` records export contracts and registered sampling recommendations. TiinyExport does not inspect LoRA or merged-checkpoint sampling declarations; checkpoint adaptation and user overrides belong to the downstream runtime. Krea's registered fixed dynamic mu (1.15) is supplied by runtime unless a scheduler override explicitly selects another policy.
