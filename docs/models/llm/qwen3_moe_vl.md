# Qwen3 MoE-VL

## Supported Model Types

| Model type | Default model | Vision / LLM layers | Context / buckets | Constraints & backends |
|---|---|---|---:|---|
| `qwen3_vl_30b_a3b` | `Qwen/Qwen3-VL-30B-A3B-Instruct` | 27 / 48 | 65536; `512:512`, `768:768`, `1024:1024`; 256, 1 | `transformers >= 5.16.1`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | image patch features and three DeepStack features |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings and state in, logits out |

```bash
tiiny-export --model-type qwen3_vl_30b_a3b --model-dir /models/Qwen3-VL-30B-A3B-Instruct --max-concurrent 2
```

## Model Module Partitioning

- **Runtime:** image preprocessing (`hidden_states`, `pos_indices`, `pos_weights`, `rotary_pos_ids`, additive `attention_mask`, `valid_patch_mask`), prompt/image-token assembly, tokenization, embedding lookup, three M-RoPE position-id tensors (`time_position_ids`, `height_position_ids`, `width_position_ids`), three DeepStack inputs (`deepstack_image_embeds_{0,1,2}`, zero-filled for text-only requests), valid/past lengths, sampling and in-place KV cache bookkeeping.
- **Exported Graph:** `vision_encoder` (cache-free ViT emitting `pooler_output` and `deepstack_features_{0,1,2}`) and `llm` (48-layer MoE text decoder injecting DeepStack features after layers 0, 1 and 2, interleaved M-RoPE gather, last-token gather before the final layer's MoE FFN, final norm and LM head).
- **Copied Assets:** FP16 `token_embedding.safetensors` and tokenizer directory.

## Notes and Limitations

- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit); text quant groups are `attention` and `moe`. Native Craft text requires a TCIM runtime exposing `WeightPackage`.
- Packaging requires the compiled dynamic ViT vision artifact and both `llm` buckets.
- KV caches and M-RoPE tables cover 65536 positions; text batch size is 1, and multi-image planning follows `config.json`.
- Native parameter bindings handle both `[expert, in, out]` and HF `[expert, out, in]` expert tensor layouts; validate sparse quantized VLM accuracy on target checkpoints before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md).

## License and Attribution

Reviewed on 2026-10-23. Code attribution and checkpoint terms are separate. This section records verified upstream references; it does not grant a license for tiiny_export's original additions or certify release readiness. See the packaged [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt) and [license origins/checksums](../../../tiiny_export/exporters/llm/licenses/sources.json).

### Code Sources

Transformers model references below use [v5.16.1, `93c8b7b48596`](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd); its [Apache-2.0 license and copyright statement](../../../tiiny_export/exporters/llm/licenses/LICENSE.transformers.txt) accompany the Python package. References identify the reviewed implementation, not the unrecorded original copy revision.

| Local scope | Upstream reference | Attribution / local changes |
|---|---|---|
| [qwen3_moe_vl/craft/](../../../tiiny_export/exporters/llm/qwen3_moe_vl/craft) | [qwen3_vl_moe/modeling_qwen3_vl_moe.py](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models/qwen3_vl_moe/modeling_qwen3_vl_moe.py) | Native Craft declarations implement Qwen3-VL MoE forward computation. |

### Default Checkpoint Terms

These rows cover only the default identifiers in the family's `specs.py`. Revision links freeze the evidence reviewed here; the exporter still loads the caller's local checkpoint and does not pin it to these revisions. A custom checkpoint needs its own review.

| Checkpoint / reviewed revision | Declared terms | Evidence |
|---|---|---|
| `Qwen/Qwen3-VL-30B-A3B-Instruct` — `9c4b90e1e4ba` | apache-2.0 (model-card declaration; no root license file listed) | [model card](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/blob/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c/README.md) |

### Distribution Scope

The source/wheel attribution inventory does not automatically accompany generated runtime packages. Before sharing ONNX/HMM, embeddings, tokenizer/processor assets or copied scripts, review the actual checkpoint revision and carry its applicable license, attribution, NOTICE and use-policy materials. Compilation or quantization does not by itself establish new distribution permissions. Toolchain licensing is reviewed separately from this model page.
