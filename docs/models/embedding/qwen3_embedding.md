# Qwen3 Embedding

## Supported Model Types

| Model type | Default model | Version & backend support | Context / bucket | Layers |
|---|---|---|---|---:|
| `qwen3_embedding_0.6b` | `Qwen/Qwen3-Embedding-0.6B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 28 |
| `qwen3_embedding_4b` | `Qwen/Qwen3-Embedding-4B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 36 |
| `qwen3_embedding_8b` | `Qwen/Qwen3-Embedding-8B` | No `transformers` bound (must support Qwen3); `craft` | 8192 / 512 | 36 |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_encoder` | 512-token input; 8192-token cache | Native Craft | Last valid token hidden state |

```bash
tiiny-export --model-type qwen3_embedding_0.6b --model-dir /models/Qwen3-Embedding-0.6B --max-concurrent 1
```

## Model Module Partitioning

- **Runtime**: task instructions, tokenization, embedding lookup, padding, valid lengths (`current_input_length`), cache and RoPE offsets (`past_seq_length`), L2 normalization (`normalize: true` in `config.json`), and optional dimension selection.
- **Exported graph (`Native Craft`)**: causal Qwen3 backbone, last-valid-token gather at `current_input_length - 1`, and final norm, returning `embeds` of shape `[1, 1, hidden_size]` (no LM head and no in-graph L2 normalization).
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
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `apache-2.0` | None listed |
| [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b) | `5cf2132abc99cad020ac570b19d031efec650f2b` | `apache-2.0` | None listed |
| [Qwen/Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af) | `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` | `apache-2.0` | [LICENSE](https://huggingface.co/Qwen/Qwen3-Embedding-8B/blob/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af/LICENSE) |
