# Qwen3.5 / Qwen3.6 MoE Vision-Language Model

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `qwen3_5_35b_a3b` | `Qwen/Qwen3.5-35B-A3B` | 40 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `qwen3_6_35b_a3b` | `Qwen/Qwen3.6-35B-A3B` | 40 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | vision tower and merger |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | hybrid text decoding; logits and linear-attention states out |

```bash
tiiny-export --model-type qwen3_5_35b_a3b --model-dir /models/Qwen3.5-35B-A3B --max-concurrent 2
```

## Model Module Partitioning

- **Runtime:** tokenization, image preprocessing, patch ordering, embedding insertion, separate M-RoPE `time_position_ids` / `height_position_ids` / `width_position_ids` (published under `text_position_inputs`; text-only requests pass matching sequential positions), `linear_attn_mask` for padded prefill, sampling, KV bookkeeping and conv/recurrent state feedback.
- **Exported Graph:** `vision_encoder` (consumes `hidden_states`, `pos_indices`, `pos_weights`, `rotary_pos_ids`, `attention_mask` and `valid_patch_mask`; returns `merged_hidden_states`) and `llm` (hybrid Gated DeltaNet + full-attention MoE decoder with shared expert, final norm and LM head; prefill uses `GDRBlockTriInverse` / `GDRChunkScan` updating recurrent state in place, decode uses `GDRRecurrentScan` returning updated recurrent state, both return convolution states, and full-attention KV caches update in place).
- **Copied Assets:** `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Checkpoints must contain `vision_config` and `model.visual.*` safetensors weights; vision dimensions must be multiples of `patch_size * spatial_merge_size`.
- Text weights default to 4-bit `ssfp` (`--int8` selects 8-bit); vision uses 8-bit `ssfp` independently of `--int8`. Quant groups are `attention`, `ffn`/`mlp` (shared expert) and `moe` (router and sparse experts).
- Cache and precomputed RoPE are capped at 65536 even if the checkpoint advertises a longer context; padded prefill requires `linear_attn_mask`, and compiler/runtime must support `GDRBlockTriInverse`, `GDRChunkScan` and `GDRRecurrentScan`.
- Packaging requires `vision_encoder` and both `llm` buckets; validate quantized accuracy on target runtime before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [qwen3_5_moe/craft/](../../../tiiny_export/exporters/llm/qwen3_5_moe/craft) | [qwen3_5_moe/modeling_qwen3_5_moe.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) | Native Craft declarations implement Qwen3.5 MoE forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `Qwen/Qwen3.5-35B-A3B` — `59d61f3ce65a` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/LICENSE) |
| `Qwen/Qwen3.6-35B-A3B` — `995ad96eacd9` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/995ad96eacd98c81ed38be0c5b274b04031597b0/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/995ad96eacd98c81ed38be0c5b274b04031597b0/LICENSE) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
