# Gemma 4 Vision-Language Model

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `gemma4_26b_a4b` | `google/gemma-4-26B-A4B-it` | 30 | 65536; 256, 1 | `transformers >= 5.16.1`; `craft` |
| `gemma4_31b` | `google/gemma-4-31B-it` | 60 | 65536; 256, 1 | `transformers >= 5.16.1`; `craft` |
| `gemma4_12b` | `google/gemma-4-12B-it` | 48 | 65536; 256, 1 | `transformers >= 5.16.1`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | visual embeddings |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | text decoder and LM head |

```bash
tiiny-export --model-type gemma4_12b --model-dir /models/gemma-4-12B-it
```

## Model Module Partitioning

- **Runtime:** tokenization, image preprocessing, valid-patch selection, position/RoPE and pooling inputs, embedding lookup and insertion, sliding/local mask construction, sampling and cache bookkeeping.
- **Exported Graph:** `vision_encoder` (12B uses a unified patch projection; other variants use encoder, spatial pooling and projection) and `llm` (four-input embedding/lengths/sliding-mask ABI, separate sliding/global head dimensions, K=V full attention, proportional RoPE tables, layer scalars, dense/parallel GELU-tanh MoE branches, final norm and LM head).
- **Copied Assets:** scaled `token_embedding.safetensors` (already includes `sqrt(hidden)`; runtime must not scale again, while tied LM heads bind the unscaled source embedding) and tokenizer files.

## Notes and Limitations

- Vision uses 8-bit `ssfp`, independent of `--int8`, and does not consume `--quant-groups`. Text defaults to 4-bit `ssfp` (`--int8` selects 8-bit); quant groups are `attention`, `ffn` and `moe`.
- Text sliding-window size is 1024 and context capacity is 65536. With `vision.bidirectional_attention=true`, local layers use `(causal OR same-image) AND sliding-window` visibility while full-attention layers stay causal.
- Per-expert scale applies to normalized routing weights after expert selection rather than being folded into low-precision projection weights. Shared-KV/per-layer-input Gemma4-E uses its separate exporter.
- Packaging requires `vision_encoder` and both `llm` buckets; validate MoE and quantized VLM runtime accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), and [shared LLM ABI](../common/llm-abi.md) for shared build, stage, and input contracts.

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [gemma4/craft/](../../../tiiny_export/exporters/llm/gemma4/craft) | [gemma4/modeling_gemma4.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/gemma4/modeling_gemma4.py), [gemma4_unified/modeling_gemma4_unified.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py) | Native Craft declarations implement Gemma 4 forward computation. |
| [gemma4_e/craft/](../../../tiiny_export/exporters/llm/gemma4_e/craft) | [gemma4/modeling_gemma4.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/gemma4/modeling_gemma4.py) | Native Craft declarations (`gemma4_e/craft/model.py` retains the upstream copyright reference). |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `google/gemma-4-26B-A4B-it` — `4d7ae4984b7d` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md), [publisher terms](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `google/gemma-4-31B-it` — `842da3794eaa` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md), [publisher terms](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `google/gemma-4-12B-it` — `707f0a3b8a3c` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/google/gemma-4-12B-it/blob/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7/README.md), [publisher terms](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `google/gemma-4-E2B-it` — `3e22461f65e8` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/google/gemma-4-E2B-it/blob/3e22461f65e89153144f8adb70e3b8c2cc9845a7/README.md), [publisher terms](https://ai.google.dev/gemma/docs/gemma_4_license) |
| `google/gemma-4-E4B-it` — `ee0ef6023621` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/google/gemma-4-E4B-it/blob/ee0ef6023621cff504d758262d4e04895a5af4a2/README.md), [publisher terms](https://ai.google.dev/gemma/docs/gemma_4_license) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
