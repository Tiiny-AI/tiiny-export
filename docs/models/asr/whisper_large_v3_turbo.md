# Whisper Large-v3-Turbo

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `whisper_large_v3_turbo` | `openai/whisper-large-v3-turbo` | `transformers >= 4.57.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `encoder_conv` | fixed `[1, 128, 3000]` log-mel | CPU ONNX | Two FP32 `Conv1d` + GELU stem layers outputting `[1, 1500, 1280]` |
| `encoder` | `1536` positions (`1500` valid padded to 64-aligned `1536`) | Craft | Sinusoidal/learned positional addition, 32 encoder layers, final LayerNorm, and pre-projected cross-attention `K`/`V` tensors for all 4 decoder layers |
| `decoder` | prefill `256`, decode `1` (`512`-slot self-attn KV cache) | Craft | 4 decoder layers (self-attention + cross-attention over `1536` encoder slots), final LayerNorm, and tied `logits` head |

```bash
tiiny-export --model-type whisper_large_v3_turbo \
  --model-dir /models/whisper-large-v3-turbo
```

## Model Module Partitioning

- **Runtime-only**: 16 kHz resampling, 30-second (`3000`-frame) 128-bin Slaney log10-mel extraction, padding `encoder_conv` output from `1500` to `1536` frames + additive `cross_attention_mask` (`0` on `0..1499`, `-65504` on `1500..1535`), Whisper SOT/language/task/timestamp prompt assembly, token suppression (`suppress_tokens`, `begin_suppress_tokens`), and greedy/sampled decoding up to `max_target_positions` (`448`).
- **Native Craft (`encoder`, `decoder`)**: 32-layer encoder emitting precomputed `cross_key_{0..3}` / `cross_value_{0..3}` and 4-layer decoder sharing in-place `HMFP8` self-attention KV caches between `256` prefill and `1` decode.
- **CPU ONNX (`encoder_conv`)**: lightweight FP32 1-D convolution stem (`whisper_conv_cpu_export.py`).
- **Copied runtime assets**: `token_embedding.safetensors`, decoding metadata in `config.json` (copied from `generation_config.json`), and Whisper tokenizer files.

## Notes and Limitations

- **Quantization defaults**: `encoder` and `decoder` default to W8A8 with `HMFP8` self-attention KV caches.
- **64-alignment contract**: the Craft encoder operates on `1536` positions (64-aligned from Whisper's `1500` frames) with zero-padded trailing positional embeddings; runtime masks slots `1500..1535` via `cross_attention_mask`.
- **On-device demo**: `python -m tiiny_example.asr.whisper.demo --model-dir <package> --audio sample.wav`.
