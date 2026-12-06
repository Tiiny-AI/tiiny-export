# Llama and MiniCPM5 Text LLM

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `llama_3_1_8b` | `meta-llama/Llama-3.1-8B-Instruct` | 32 | 65536; 256, 1 | no `transformers` bound; `craft` |
| `llama_3_2_1b` | `meta-llama/Llama-3.2-1B-Instruct` | 16 | 65536; 256, 1 | no `transformers` bound; `craft` |
| `llama_3_2_3b` | `meta-llama/Llama-3.2-3B-Instruct` | 28 | 65536; 256, 1 | no `transformers` bound; `craft` |
| `minicpm5_1b` | `OpenBMB/MiniCPM5-1B` | 24 | 65536; 256, 1 | no `transformers` bound; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type llama_3_1_8b --model-dir /models/Llama-3.1-8B-Instruct --output-name llama-runtime
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, sampling, valid/past length inputs (`[1]` int32, batch size 1) and in-place KV cache bookkeeping (all K caches then all V caches in layer order; causality derives from `past_seq_length` with no mask or position-id input).
- **Exported Graph:** causal GQA decoder layers with Llama 3 RoPE scaling (preserving explicit `head_dim` for MiniCPM5), last-token gather before the final layer's FFN, final RMSNorm and LM head.
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit). Quant groups are `attention`, `mlp` and `lmhead` (not `ffn` or `moe`). Native Craft defaults to HMFP KV caches.
- `minicpm5_1b` reuses the Llama exporter and must load as `LlamaForCausalLM` / `LlamaModel`.
- Supports both tied and untied input embeddings and LM-head weights.
- RoPE covers `max(context_length, max_position_embeddings)`; dynamic RoPE types are rejected. Validate quantized accuracy (SSFP4 vs `--int8`) on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [llama/craft/](../../../tiiny_export/exporters/llm/llama/craft) | [llama/modeling_llama.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/llama/modeling_llama.py) | Native Craft declarations implement Llama forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` — `0e9e39f249a1` | llama3.1 | [model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/0e9e39f249a16976918f6564b8830bc894c89659/README.md), [LICENSE](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/0e9e39f249a16976918f6564b8830bc894c89659/LICENSE) |
| `meta-llama/Llama-3.2-3B-Instruct` — `0cb88a4f764b` | llama3.2 | [model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/0cb88a4f764b7a12671c53f0838cd831a0843b95/README.md), [LICENSE.txt](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/0cb88a4f764b7a12671c53f0838cd831a0843b95/LICENSE.txt) |
| `meta-llama/Llama-3.2-1B-Instruct` — `9213176726f5` | llama3.2 | [model card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/9213176726f574b556790deb65791e0c5aa438b6/README.md), [LICENSE.txt](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/9213176726f574b556790deb65791e0c5aa438b6/LICENSE.txt) |
| `OpenBMB/MiniCPM5-1B` — `87179e5c1f45` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/OpenBMB/MiniCPM5-1B/blob/87179e5c1f455ef22e6223592d2d61351b525bfc/README.md) |

The Llama 3.1/3.2 checkpoints have their own community agreements; MiniCPM5 is listed separately because it shares an exporter, not a license. Reference copies of the [3.1](../../../tiiny_export/exporters/llm/licenses/LICENSE.llama-3.1.txt) and [3.2](../../../tiiny_export/exporters/llm/licenses/LICENSE.llama-3.2.txt) agreements are retained. Check the actual upstream agreements and applicable use policies for redistribution and attribution requirements.

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
