# Qwen3 MoE Text LLM

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `qwen3_30b_a3b` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 48 | 65536; 256, 1 | `transformers >= 5.0.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type qwen3_30b_a3b --model-dir /models/Qwen3-30B-A3B-Instruct-2507 --output-name qwen3-moe-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1) and in-place KV cache bookkeeping (all K caches then all V caches in layer order; causality derives from `past_seq_length` with no mask or position-id input).
- **Exported Graph:** 48-layer sparse MoE decoder with per-head Q/K RMSNorm, precomputed RoPE sliced by `past_seq_length`, router softmax and fused MoE expert blocks (repacked at export time from individual or fused gate/up/down tensors), last-token gather before the final layer's MoE FFN, final RMSNorm and LM head (`[1, 1, vocab_size]`).
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `moe`; the LM head uses base weight precision. Native Craft defaults to HMFP KV caches.
- Supports tied and untied input embeddings and LM-head weights. Rejects sliding-window attention, non-SiLU activations, attention bias, dynamic RoPE and mixed dense/sparse layers (`mlp_only_layers`, `decoder_sparse_step != 1`).
- RoPE tables are built for the configured cache capacity.
- Floating Torch reference execution via `craft.Session` does not invoke SSFP quantization (BF16 checks remain sensitive to FP32/BF16 router tie-breaks); validate quantized accuracy on target runtime before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [qwen3_moe/craft/](../../../tiiny_export/exporters/llm/qwen3_moe/craft) | [qwen3_moe/modeling_qwen3_moe.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) | Native Craft declarations implement Qwen3 MoE forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` — `0d7cf23991f4` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe/LICENSE) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
