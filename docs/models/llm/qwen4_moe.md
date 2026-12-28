# Qwen4-MoE Vision-Language Model (`Qwen4-35B-A3B`)

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `qwen4_35b_a3b` | `Qwen/Qwen4-35B-A3B` | 40 | 131072; 256, 1 | `transformers >= 5.26.0`; `craft` |
| `qwen4_35b_a3b_256k` | `Qwen/Qwen4-35B-A3B` | 40 | 262144; 256, 1 | `transformers >= 5.26.0`; `craft` |

## Architecture Summary

`Qwen4-35B-A3B` extends the hybrid Qwen3.5-MoE (`3:1` Gated DeltaNet + full attention, 256 experts top-8, 27-layer dynamic ViT) with three Qwen4-specific components:

1. **4-Stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `hc_hidden_size=8192`)**:
   - Entry `Qwen4MoeStreamExpand` repeats token embeddings into 4 streams (`(1, s, 8192)`).
   - Every decoder layer applies `attn_hyper_connection` and `mlp_hyper_connection` (`Qwen4MoeGroupRMSNorm` + low-rank SiLU/Sigmoid input mixer + `2 * sigmoid(block_inject)` residual injection).
   - Final `hyper_connection_mixer` (`use_combine=False`) collapses the 4 streams directly into `(1, s, 2048)` before `lm_head` (no separate final RMSNorm).
2. **Gated DeltaNet Sigmoid Output Gate**:
   - Uses `output_gate_type="sigmoid"` (instead of `silu` in Qwen3.5).
3. **Single-Layer Per-Layer Embedding (PLE) at Layer 1 (`ple_layer_ids=[2]`)**:
   - The 128 hashed n-gram embedding shards (`160,003,584 × 128` BF16 = 40.96 GB) are quantized streaming shard-by-shard to group-32 symmetric 4-bit (`Q4_0`, `ple_ngram_q4.bin` = 11.52 GB + `ple_meta.json`), memory-mapped on host CPU with zero NPU VRAM overhead.
   - The on-NPU `Qwen4MoePLEBlock` computes `key_proj`, `value_proj`, grouped RMSNorm, signed-sqrt gate (`gate * rsqrt(clip(|gate|, 1e-5, 65504))`), and a 4-tap dilated causal depthwise convolution (`kernel=4`, `dilation=3`, state length `9`) with `ple_conv_in` / `ple_conv_out` explicit state ports.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | single-bucket dynamic ViT | Native Craft | 27-layer vision tower and merger (8-bit SSFP) |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | 40-layer Hyper-Connection hybrid MoE decoder + PLE + LM head (4-bit SSFP, HMFP8 KV cache) |
| `ple_ngram_q4.bin` | host mmap table | Q4_0 binary + `ple_meta.json` | 16-head 1..3-gram hashed PLE lookup on CPU |

```bash
tiiny-export \
  --model-type qwen4_35b_a3b \
  --model-dir /models/Qwen4-35B-A3B \
  --output-name qwen4-35b-a3b-runtime
```

## Notes and Limitations

- Export requires sufficient host RAM/disk for the 128 PLE shards (~160 GB free disk recommended; PLE shards are quantized streaming shard-by-shard to 11.52 GB `Q4_0`).
- Both `"full_attention"` and `"indexed_attention"` (emitted when re-saving `config.json` via `transformers >= 5.26`) are normalized automatically.
- QSA Indexer (`indexer_budget=2048`) is not required on NPU; Craft executes dense causal `FlashAttention` over the 10 full-attention layers with HMFP8 KV cache (~1.34 GB at 128K context).

## Optional one-token decoder

For faster text generation on the 256K Fable5 export, see [scripts/qwen4_decode](../../../scripts/qwen4_decode/README.md). It compiles a one-token graph at O3 that also returns the 32 highest scores. It reuses the installed weights, keeps the recurrent state on the NPU between calls and falls back to the full scores when the fast read is not safe. The normal CLI export does not change.

On a 48 GB Pocket, six English chats went from 20.73 to 24.04 tokens/s (median). All 1,533 generated token IDs and all finish reasons matched the original decoder across ten test cases.
