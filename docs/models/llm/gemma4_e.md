# Gemma 4 E-series Vision-Language Model

## Supported Model Types

| Model type | Default model | Layers / KV caches | Context / buckets | Constraints & backends |
|---|---|---|---:|---|
| `gemma4_e2b` | `google/gemma-4-E2B-it` | 35 / 15 | 65536; 256, 1 | `transformers >= 5.16.1`; `craft` |
| `gemma4_e4b` | `google/gemma-4-E4B-it` | 42 / 24 | 65536; 256, 1 | `transformers >= 5.16.1`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | visual embeddings |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | E-series text decoder and LM head |

```bash
tiiny-export --model-type gemma4_e2b --model-dir /models/gemma-4-E2B-it
```

## Model Module Partitioning

- **Runtime:** tokenization, image preprocessing, valid-patch selection, position/RoPE and pooling inputs, token and per-layer embedding lookup, causal sliding masks (including image tokens), image embedding insertion, sampling and cache bookkeeping.
- **Exported Graph:** `vision_encoder` (transformer encoder, spatial pooling and projection) and `llm` (PLE projection and normalization, decoder blocks, shared K/V connections, per-layer residual gates, final norm and LM head). Text graphs take five inputs: embeddings, past/current lengths, sliding mask and `per_layer_embeddings` (from `per_layer_embedding_path`). Only KV-producer layers own cache ports (`num_kv_caches` rather than `num_layers`); trailing query-only layers reuse the last full/sliding producer's K/V.
- **Copied Assets:** scaled `token_embedding.safetensors`, scaled `per_layer_embedding.safetensors` (tied LM head binds the unscaled source embedding table), and tokenizer files.

## Notes and Limitations

- Prefill and decode accept `hidden`, `valid`, `current`, `attention_mask` and `per_layer_embeddings`. Both graphs return `logits`.

- Vision uses 8-bit `ssfp`, independent of `--int8`, and does not consume `--quant-groups`. Text defaults to 4-bit `ssfp` (`--int8` selects 8-bit); Craft text quant groups are `attention` and `ffn`.
- Text sliding-window size is 512 and cache capacity is 65536; runtime must allocate caches using `num_kv_caches`.
- Packaging requires `vision_encoder`, both `llm` buckets and both embedding lookup assets.
- Native Craft deployment requires compiler support for shared-V packing-axis provenance (`decode.axis=-1` is rejected when the packing axis is unknown); validate checkpoint/compiler numerical accuracy before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), and [shared LLM ABI](../common/llm-abi.md) for shared build, stage, and input contracts.

## License and Attribution

See the [Gemma 4 attribution record](gemma4.md#license-and-attribution), including the E2B/E4B checkpoint references, and the packaged [LLM inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt). Craft declarations (`gemma4_e/craft/model.py` retains the upstream Hugging Face Transformers copyright reference) express PLE, shared-KV, and vision computation.
