# Nemotron 3 Embedding

## Supported Model Types

| Model type | Default model | Version & backend support | Layers / hidden size |
|---|---|---|---|
| `nemotron_3_embedding_1b` | `nvidia/Nemotron-3-Embed-1B-BF16` | `transformers >= 5.5.0`; `craft` | 16 / 2048 |
| `nemotron_3_embedding_8b` | `nvidia/Nemotron-3-Embed-8B-BF16` | `transformers >= 5.5.0`; `craft` | 34 / 4096 |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 1024, 2048, 4096 tokens | Native Craft | Bidirectional encoder, masked mean pooling, and L2 normalization |

```bash
tiiny-export --model-type nemotron_3_embedding_1b --model-dir /models/Nemotron-3-Embed-1B-BF16 --max-concurrent 1
```

## Model Module Partitioning

- **Runtime**: task instructions, tokenization, embedding lookup, bucket selection, padding, and additive attention mask + pooling mask construction.
- **Exported graph (`Native Craft`)**: bidirectional transformer backbone, final norm, masked mean pooling, and L2 normalization, returning normalized `embeds` of shape `[1, hidden_size]`.
- **Copied assets**: `token_embedding.safetensors`, tokenizer directory, and packaged external weights under `text_encoder/{weights.bin,weights.bin.json,<stem>.hmm}` declared via `weight_manifests`.

## Notes and Limitations

- Weights default to 4-bit `ssfp`; `--int8` selects 8-bit. `--quant-groups` accepts `attention`, `ffn`, and `base` (for head weights).
- Each bucket uses a fixed RoPE table with no KV cache or incremental decode path; requests must fit within the largest 4096-token bucket.
- Use `0` for visible keys and a large negative value for masked keys in the additive attention mask (a causal mask alters encoder behavior). The pooling mask must mark at least one valid token because the graph divides by the valid-token count without clamping.
- Packaging requires the compiled Craft bundle. See the [Craft backend guide](../../exporter/craft.md) and [CLI reference](../../reference/cli.md) for stage reruns and packaging.

## License and Attribution

Source attribution is recorded in the [embedding attribution inventory](../../../tiiny_export/exporters/embedding/THIRD_PARTY_NOTICES.txt).
Craft declarations implement Ministral3-style bidirectional attention without bundled third-party source files; related Transformers attribution and Apache-2.0 license material are retained in the [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt).

The checkpoint metadata below was reviewed on 2026-10-26. Card declarations and repository license texts
are recorded separately. These records do not establish notice propagation into generated runtime packages.

| Default checkpoint | Reviewed revision | Card declaration | Repository license/NOTICE files |
|---|---|---|---|
| [nvidia/Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16/tree/c0c9fea93ea424587517f2c59e20db9f1d6bf615) | `c0c9fea93ea424587517f2c59e20db9f1d6bf615` | `other` | [LICENSE](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16/blob/c0c9fea93ea424587517f2c59e20db9f1d6bf615/LICENSE), [NOTICE](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16/blob/c0c9fea93ea424587517f2c59e20db9f1d6bf615/NOTICE) |
| [nvidia/Nemotron-3-Embed-8B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/tree/d1f2f25730bbd775b99b29185134bc86653bf2d1) | `d1f2f25730bbd775b99b29185134bc86653bf2d1` | `other` | [LICENSE](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/blob/d1f2f25730bbd775b99b29185134bc86653bf2d1/LICENSE), [NOTICE](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/blob/d1f2f25730bbd775b99b29185134bc86653bf2d1/NOTICE) |
