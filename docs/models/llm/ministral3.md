# Ministral 3 Text LLM

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `ministral_3_3b` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 26 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |
| `ministral_3_8b` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 34 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type ministral_3_8b --model-dir /models/Ministral-3-8B-Instruct-2512-BF16 --output-name ministral3-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1) and in-place KV cache bookkeeping (causality derives from `past_seq_length` with no mask or position-id input).
- **Exported Graph:** Ministral3 text decoder stack (binding `language_model.` checkpoint weights, preserving `head_dim`, YaRN RoPE, and position-dependent Llama-4 query scaling), last-token gather before the final layer's FFN, final RMSNorm and LM head.
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory (tokenizer copy enables `fix_mistral_regex`).

## Notes and Limitations

- Only the text tower and LM head are exported; there is no vision component.
- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `ffn`. Native Craft defaults to HMFP KV caches and supports tied or untied heads.
- RoPE uses the text checkpoint's `max_position_embeddings` without extending it to the 65536-token cache; dynamic RoPE types are rejected.
- Attention is plain causal; the sliding-window mask branch is not reproduced. Validate quantized accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [ministral3/craft/](../../../tiiny_export/exporters/llm/ministral3/craft) | [ministral3/modeling_ministral3.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/ministral3/modeling_ministral3.py), [mistral3/modeling_mistral3.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/mistral3/modeling_mistral3.py) | Native Craft declarations implement Ministral 3 forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `mistralai/Ministral-3-3B-Instruct-2512-BF16` — `b6d637bef239` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/blob/b6d637bef2393152b3da2b2fde72eecdee30557e/README.md) |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` — `f6fae9795746` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/blob/f6fae9795746f63c9be8344932f01275f3c63734/README.md) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
