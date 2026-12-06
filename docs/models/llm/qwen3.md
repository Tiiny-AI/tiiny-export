# Qwen3 Text LLM

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `qwen3_0.6b` | `Qwen/Qwen3-0.6B` | 28 | 65536; 256, 1 | `transformers >= 4.57.6`; `craft` |
| `qwen3_4b` | `Qwen/Qwen3-4B-Instruct-2507` | 36 | 65536; 256, 1 | `transformers >= 4.57.6`; `craft` |
| `qwen3_8b` | `Qwen/Qwen3-8B` | 36 | 65536; 256, 1 | `transformers >= 4.57.6`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type qwen3_0.6b --model-dir /models/Qwen3-0.6B --output-name qwen3-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1) and in-place KV cache bookkeeping (all K caches then all V caches in layer order; causality derives from `past_seq_length` with no mask or position-id input).
- **Exported Graph:** causal GQA decoder with per-head Q/K RMSNorm, precomputed RoPE table sliced by `past_seq_length`, last-token gather before the final layer's FFN, final RMSNorm and LM head (`[1, 1, vocab_size]`).
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention` and `mlp`. Native Craft defaults to HMFP KV caches.
- Supports tied or untied input embeddings and LM-head weights, and rejects checkpoints with non-SiLU activations, attention bias, sliding windows or dynamic RoPE.
- RoPE covers `max(context_length, max_position_embeddings)`; validate quantized accuracy on target runtime before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [qwen3/craft/](../../../tiiny_export/exporters/llm/qwen3/craft) | [qwen3/modeling_qwen3.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3/modeling_qwen3.py) | Native Craft declarations implement Qwen3 forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `Qwen/Qwen3-0.6B` — `c1899de289a0` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE) |
| `Qwen/Qwen3-4B-Instruct-2507` — `cdbee75f17c0` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE) |
| `Qwen/Qwen3-8B` — `b968826d9c46` | apache-2.0 | [model card](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/README.md), [LICENSE](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/LICENSE) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
