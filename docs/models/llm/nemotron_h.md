# Nemotron-H / Nemotron 3 Nano 4B

## Supported Model Types

| Model type | Default model | Layers | Context / buckets | Constraints & backends |
|---|---|---:|---|---|
| `nemotron3_nano_4b` | `NVIDIA-Nemotron-3-Nano-4B` | 42 (21 Mamba2, 4 attention, 17 MLP) | 65536; 256, 1 | `transformers >= 5.0`; `craft` only |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | prefill `[256]`, decode `[1]` | native Craft | hybrid backbone, final RMSNorm and last-valid-token LM head |
| `text_runtime` | runtime and tokenizer assets | `runtime` | tokenizer and config assets |

```bash
tiiny-export --model-type nemotron3_nano_4b --model-dir /models/NVIDIA-Nemotron-3-Nano-4B --max-concurrent 1
```

## Model Module Partitioning

- **Runtime:** tokenization, embedding lookup, right padding, valid/past lengths, padding masks, sampling and persistent state (`conv_x`, `conv_bc`, recurrent SSD states and attention KV buffers). Prefill updates recurrent state in place and returns both convolution histories; decode returns those histories and the new recurrent state; attention updates writable KV buffers.
- **Exported Graph:** 42-layer Mamba2 (scalar per-head decay, ordinary SSD accumulation, four-tap biased convolution, gated group RMS after `value * silu(gate)`), causal GQA without RoPE or Q/K normalization, squared-ReLU MLP without gate projection, final RMSNorm and LM head.
- **Copied Assets:** `token_embedding.safetensors` (key `weight`) and tokenizer files.

## Notes and Limitations

- Craft-only exporter; reads JSON config directly without executing checkpoint Python files or CUDA/Triton Mamba kernels. Projection biases, finite time-step clipping and FP32 residual storage are unsupported.
- Batch size is 1; context capacity must be a multiple of 64 (`>= 256`), and custom prefill buckets must be multiples of 64 up to 8192 (packaged runtime presets use 256 and 1).
- Mamba value channels are padded from 80 to 128 at parameter binding (`[1, 96, 128, 128]` in `[batch, head, key, value]` order; gated group RMS scales epsilon by `80/128` and affine weights by `sqrt(80/128)`) without in-graph Pad/Slice; runtime must retain the padded layout.
- Default weight precision is SSFP4 (`--int8` selects SSFP8); `--quant-groups` accepts dense `attention` and `ffn` groups.
- Production shared weights require a TCIM runtime exposing `WeightPackage`; validate quantized accuracy on target hardware before deployment.
- See [Craft backend](../../exporter/craft.md), [CLI reference](../../reference/cli.md), and [shared LLM ABI](../common/llm-abi.md).

## License and Attribution

Native Craft declarations (`nemotron_h/craft/`) declare explicit Mamba2/attention/MLP parameters and graphs compatible with NVIDIA/Hugging Face `modeling_nemotron_h.py` (Apache-2.0, `Copyright 2024 The HuggingFace Inc. team` and `Copyright 2025 NVIDIA CORPORATION`). See the [LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt); upstream checkpoint terms (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` or caller-provided checkpoints) remain separate from source-code licensing.
