# MiniCPM-V 4.6

## Supported Model Types

| Model type | Default model | Vision / LLM layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `minicpmv4_6` | `openbmb/MiniCPM-V-4.6` | 27 / 24 | 65536; `448:448`; 256, 1 | `transformers >= 5.7.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | vision tower and 2×2 merger (256 image tokens per tile) |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | hybrid Qwen3.5 text tower and LM head |

```bash
tiiny-export --model-type minicpmv4_6 --model-dir /path/to/MiniCPM-V-4.6 --max-concurrent 2
```

## Model Module Partitioning

- **Runtime:** image resizing/slicing (`448×448` tiles in `downsample_mode="4x"`), tokenization, embedding lookup, sampling, single position axis, `linear_attn_mask`, past/current lengths, and KV/state feedback.
- **Exported Graph:** `vision_encoder` (27-layer vision tower with 2×2 merger over 32×32 patches and 70×70 base position grid) and `llm` (24-layer 3-linear/1-full attention decoder and LM head; five text inputs: embeddings, one position axis, past/current lengths and `linear_attn_mask`). Prefill updates recurrent GDN inputs in place and returns 18 convolution caches; decode returns logits, 18 convolution caches and 18 recurrent states for the next step alongside full-attention KV buffers.
- **Copied Assets:** `token_embedding.safetensors` and tokenizer/processor assets.

## Notes and Limitations

- Only `4x` downsampling (`448×448` tiles) is exported; the in-ViT window-attention merger used by other downsample modes is skipped, and runtime rejects tiles without a matching exported profile.
- Text cache and RoPE are capped at 65536; prefill and decode buckets are fixed at 256 and 1.
- Text export defaults to 4-bit `ssfp`. Native Craft rejects an 8-bit head for the partial 248094-entry vocabulary tile (file-backed packed si16 G32E8S11 weight splitting unsupported), while `attention` and `ffn`/`mlp` quant groups may independently select 4 or 8 bits.
- Packaging requires `vision_encoder` and both `llm` buckets; validate quantized accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), and [shared LLM ABI](../common/llm-abi.md).

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under [Apache-2.0](../../../LICENSE). `minicpmv4_6/` loads configs/weights at export time. See the [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt); upstream checkpoint terms remain separate and require independent review.
