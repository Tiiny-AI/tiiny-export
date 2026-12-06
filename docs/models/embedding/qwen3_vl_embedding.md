# Qwen3-VL Embedding

## Supported Model Types

| Model type | Default model | Version & backend support | Context / text bucket | Vision / text layers |
|---|---|---|---|---|
| `qwen3_vl_embedding_2b` | `Qwen/Qwen3-VL-Embedding-2B` | `transformers >= 5.0.0`; `craft` | 16384 / 512 | 24 / 28 |
| `qwen3_vl_embedding_8b` | `Qwen/Qwen3-VL-Embedding-8B` | `transformers >= 5.0.0`; `craft` | 16384 / 512 | 27 / 36 |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | Single dynamic bucket | Native Craft | Image embeddings and three DeepStack feature outputs |
| `llm` | 512-token input; 16384-token cache | Native Craft | Last valid token hidden state |

```bash
tiiny-export --model-type qwen3_vl_embedding_2b --model-dir /models/Qwen3-VL-Embedding-2B --max-concurrent 1
```

## Model Module Partitioning

- **Runtime**: instructions, tokenization, 32-pixel-aligned image resize and patch preparation, vision position/rotary indices and masks, token embedding lookup, image and DeepStack feature scattering (zero DeepStack features for text-only requests), M-RoPE time/height/width position IDs, valid lengths, cache bookkeeping, and L2 normalization of the returned vector.
- **Exported graphs (`Native Craft`)**: vision encoder with patch merging and three DeepStack outputs, and causal text backbone with last-valid-token gathering and final norm, returning `[1, 1, hidden_size]` `embeds` (not L2-normalized in-graph).
- **Copied assets**: `token_embedding.safetensors`, tokenizer/processor files, and packaged external weights under `<component>/{weights.bin,weights.bin.json,<stem>.hmm}` declared in `weight_manifests`.

## Notes and Limitations

- Weights default to 4-bit `ssfp`; `--int8` selects 8-bit. `--quant-groups` accepts `attention`, `ffn`, and `base`.
- `vision_encoder` compiles as a single dynamic bucket (`vision_ports_path`, `dynamic_vision` in `config.json`).
- Text batch size is 1 with a 16384-token KV cache updated in place. Packaging requires the vision artifact(s), `llm` bucket, and embedding/tokenizer assets.
- See the [Craft backend guide](../../exporter/craft.md), [LLM ABI](../common/llm-abi.md), [RoPE conventions](../common/rope.md), and [CLI reference](../../reference/cli.md) for ABI, RoPE, and packaging rules.

## License and Attribution

Source adaptations are recorded in the [embedding attribution inventory](../../../tiiny_export/exporters/embedding/THIRD_PARTY_NOTICES.txt).
The remaining Craft declarations adapt Qwen3-VL computation; the backbone and processor are supplied by Transformers.
The original external revision and separate source license for the imported embedding/demo helper were not recorded.

The checkpoint metadata below was reviewed on 2026-10-26. Card declarations and repository license texts
are recorded separately. These records do not establish notice propagation into generated runtime packages.

| Default checkpoint | Reviewed revision | Card declaration | Repository license/NOTICE files |
|---|---|---|---|
| [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | `apache-2.0` | None listed |
| [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) | `2c4565515e0f265c6511776e7193b22c0968ddc7` | `apache-2.0` | None listed |
