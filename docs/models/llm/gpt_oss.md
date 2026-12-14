# GPT-OSS Text LLM

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `gpt_oss_20b` | `unsloth/gpt-oss-20b-BF16` | 24 | 65536; 256, 1 | `transformers >= 4.57.6`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings, lengths and sliding mask in, logits out |

```bash
tiiny-export --model-type gpt_oss_20b --model-dir /models/gpt-oss-20b-BF16 --output-name gpt-oss-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1), additive sliding-window `attention_mask` (`[1, 1, current_input_length, mask_length]` FP32, with `mask_length = aligned(sliding_window + bucket - 1, 16)` → 384 prefill / 128 decode), and cache bookkeeping (one K/V pair per layer updated in place).
- **Exported Graph:** alternating sliding-window and full-attention decoder layers with per-head FP16 attention sinks and q/k/v/o biases, YaRN RoPE sliced by `past_seq_length`, fused OSS MoE blocks (`glu_oss`, `limit=7.0`, split/transposed `gate_up_proj` and `down_proj` with biases), last-token gather before the final layer's MoE FFN, final RMSNorm and LM head.
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Prefill and decode accept `hidden`, `past`, `current` and `mask`. Both graphs return `logits`.

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `moe`. Native Craft defaults to HMFP full-attention caches and FP16 sliding caches.
- `sliding_window=128` is published in `config.json`. Sliding layers read only the trailing 128-token window (using sliding caches of `ceil((128 + tokens - 1)/16)*16`).
- Floating Torch reference execution through `craft.Session` validates graph wiring without SSFP quantization (MTP compaction unsupported); compiled NPU/ISIM execution and quantized accuracy must be validated on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [gpt_oss/craft/](../../../tiiny_export/exporters/llm/gpt_oss/craft) | [gpt_oss/modeling_gpt_oss.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/gpt_oss/modeling_gpt_oss.py) | Native Craft declarations implement GPT-OSS forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `unsloth/gpt-oss-20b-BF16` — `5a6fe4c0c1a8` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/unsloth/gpt-oss-20b-BF16/blob/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e/README.md) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
