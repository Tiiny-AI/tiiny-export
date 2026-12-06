# SenseNova U1 / U1.5

## Supported Model Types

| Model type | Default checkpoint | Transformers constraint | Backends |
|---|---|---|---|
| `sensenova_u1_8b_mot_infographic` | `SenseTime/SenseNova-U1-8B-MoT-Infographic` | `>=4.57.0` | `craft` |
| `sensenova_u1_5_8b_mot_sft` | `SenseTime/SenseNova-U1.5-8B-MoT-SFT` | `>=4.57.0` | `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_prefill` | 256 tokens | Native Craft | Text prefix/cache initialization |
| `text_decode` | 1 token | Native Craft | Text generation with cache |
| `image_embedder` | Generation image embedding | CPU ONNX | Pixel patch embedding |
| `image_condition_embedder` | Reference image embedding | CPU ONNX | Reference patch embedding |
| `image_condition_prefill` | 1024 image tokens | Native Craft | Reference prefix/cache update |
| `denoiser` (U1) | Dynamic capacity | Native Craft | RGB pixel prediction |
| `image_llm_core` (U1.5) | Dynamic capacity | Native Craft | Image hidden features |
| `pixel_head` (U1.5) | Dynamic spatial shape | CPU ONNX | FP16 pixel prediction |

```bash
tiiny-export --model-type sensenova_u1_5_8b_mot_sft --model-dir /models/SenseNova-U1.5-8B-MoT-SFT
```

## Model Module Partitioning

- **Runtime:** tokenization, image patch packing (effective patch size 32), cache offsets, RoPE and additive masks, pixel-to-velocity conversion, and diffusion updates.
- **Exported graphs:** pixel prediction without a VAE. U1 predicts RGB pixels directly in `denoiser`; U1.5 splits NPU `image_llm_core` from CPU `pixel_head`. NPU components share device KV state under `weights/unified_model/`.
- **Copied assets:** `token_embedding.safetensors`, `rotary_embedding.safetensors`, tokenizer files, scheduler preset, and CPU ONNX components.
- **Prefix cache contract:** shared persistent prefix KV capacity is 12,288 tokens (text budget 8192 with up to 4096 generated thinking tokens; up to 10 reference images bounded by 1024² pixels each and 10,240 reference tokens). Text prefill uses 256-token chunks and reference prefill uses 1024-token chunks without splitting bidirectional image blocks; target K/V is concatenated transiently without write-back (`12288 + bucket_tokens`).

## Notes and Limitations

- Craft uses a dynamic capacity covering all advertised sizes (416..2752 pixels per axis, including 2048×2048, 2400×1792 / 1792×2400, 2752×1536 / 1536×2752, 2560×1600 / 1600×2560, and smaller presets). Config publishes 32-aligned dimensions (432-pixel profiles require internal alignment to 448).
- Runtime must pad inputs to the selected image bucket, mask invalid tokens, and trim predictions to the real image length.
- Craft weights default to 4-bit (`--int8` selects 8-bit). `--quant-groups` accepts `text_prefill`, `text_decode`, `image_condition_prefill`, `image_llm_core`, `denoiser`, `unified_model`, `attention`, and `ffn`. CPU ONNX components keep their own precision.
- See [shared image export conventions](README.md#shared-export-conventions), the [Craft backend guide](../../exporter/craft.md), [RoPE conventions](../common/rope.md), and the [CLI reference](../../reference/cli.md) for shared options and stage reruns.

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). Bundled `native/models/neo_unify/` files (`configuration_neo_chat.py`, `configuration_neo_vit.py`, `modeling_fm_modules.py`, `modeling_neo_vit.py`) are adapted from `OpenSenseNova/SenseNova-U1` under Apache-2.0 for CPU ONNX export and carry explicit upstream attribution headers. Consult SenseNova U1 / U1.5 checkpoint terms and the [image generation attribution inventory](../../../tiiny_export/exporters/image_gen/THIRD_PARTY_NOTICES.txt) before redistributing generated packages.
