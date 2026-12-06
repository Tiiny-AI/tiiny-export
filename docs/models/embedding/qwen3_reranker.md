# Qwen3 Reranker

## Supported Model Types

| Model type | Default model | Version & backend support | Context / bucket | Layers |
|---|---|---|---|---:|
| `qwen3_reranker_0.6b` | `Qwen/Qwen3-Reranker-0.6B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 28 |
| `qwen3_reranker_4b` | `Qwen/Qwen3-Reranker-4B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 36 |
| `qwen3_reranker_8b` | `Qwen/Qwen3-Reranker-8B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 36 |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512-token input; 8192-token cache | Native Craft | Two logits (`yes`, `no`) for query/document scoring |

```bash
tiiny-export --model-type qwen3_reranker_0.6b --model-dir /models/Qwen3-Reranker-0.6B --max-concurrent 1
```

## Model Module Partitioning

- **Runtime**: query/document instructions and formatting, tokenization, embedding lookup, padding, valid lengths (`current_input_length`), cache and RoPE offsets (`past_seq_length`), and conversion of the two output logits into a `yes` relevance probability.
- **Exported graph (`Native Craft`)**: causal Qwen3 backbone, last-valid-token gather, final norm, and a two-row reranker head retaining the `yes` and `no` LM-head rows in that order (`score_token_order: ["yes", "no"]` in `config.json`), returning `[1, 1, 2]` logits (output named `embeds`; no embedding normalization).
- **Copied assets**: `token_embedding.safetensors`, tokenizer directory, and packaged external weights under `text_encoder/{weights.bin,weights.bin.json,<stem>.hmm}` declared in `weight_manifests`.

## Notes and Limitations

- Weights default to 4-bit `ssfp`; `--int8` selects 8-bit. `--quant-groups` accepts `attention`, `ffn`, and `base`.
- Input shape is fixed at 512 tokens with batch size 1; KV caches hold 8192 tokens and update in place.
- Does not run strip during packaging; packaging requires the `text_encoder` artifact and embedding/tokenizer assets.
- See the [Craft backend guide](../../exporter/craft.md), [LLM ABI](../common/llm-abi.md), [RoPE conventions](../common/rope.md), and [CLI reference](../../reference/cli.md) for ABI, RoPE, and packaging rules.

## License and Attribution

Source adaptations are recorded in the [embedding attribution inventory](../../../tiiny_export/exporters/embedding/THIRD_PARTY_NOTICES.txt).
The shared Qwen3 Craft declarations are covered by the [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt).

The checkpoint metadata below was reviewed on 2026-10-26. Card declarations and repository license texts
are recorded separately. These records do not establish notice propagation into generated runtime packages.

| Default checkpoint | Reviewed revision | Card declaration | Repository license/NOTICE files |
|---|---|---|---|
| [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473) | `e61197ed45024b0ed8a2d74b80b4d909f1255473` | `apache-2.0` | None listed |
| [Qwen/Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B/tree/22e683669bc0f0bd69640a1354a6d0aebcfeede5) | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` | `apache-2.0` | None listed |
| [Qwen/Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B/tree/77d193c791ed757ca307ee72715aa132723da912) | `77d193c791ed757ca307ee72715aa132723da912` | `apache-2.0` | None listed |
