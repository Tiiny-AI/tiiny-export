# MiniCPM-V 4.5

## Supported Model Types

| Model type | Default model | Vision / LLM layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `minicpmv4_5` | `openbmb/MiniCPM-V-4_5` | 27 / 36 | 65536; `448:448`, `896:896`, `1120:1120`; 256, 1 | `transformers >= 5.0.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | 64 image embeddings per 448×448 tile |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type minicpmv4_5 --model-dir /models/MiniCPM-V-4_5 --max-concurrent 2
```

## Model Module Partitioning

- **Runtime:** image preprocessing, tile-to-prompt token assembly (`image_token_id`), vision `position_ids` (`[1, 1024]` int64 into the 70×70 table) and additive `patch_attention_mask` (`[1, 32, 32]` FP16, `0` valid / `finfo.min` padding), tokenization, embedding lookup, sampling and in-place KV cache bookkeeping (no text position or mask input).
- **Exported Graph:** `vision_encoder` (27-layer dynamic SigLIP + resampler emitting 64 image tokens per 1024-patch tile) and `llm` (36-layer Qwen3-style decoder, last-token gather before the final layer's FFN, final norm and LM head).
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Both graphs default to 4-bit `ssfp`. Native Craft currently rejects an 8-bit head for the partial 151748-entry vocabulary tile (`[1, 1, 151748]` logits without alignment Pad/Slice) because the compiler cannot split file-backed packed si16 SSFP weights. Text quant groups accept `attention` and `ffn` (or `mlp`); vision groups have no effect.
- Text KV cache holds 65536 tokens and RoPE covers `max(context_length, max_position_embeddings)`.
- Packaging requires every declared vision profile and both `llm` buckets; validate quantized accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `minicpmv4_5/` loads configs/weights at export time. See the [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt); upstream checkpoint terms remain separate and require independent review.
