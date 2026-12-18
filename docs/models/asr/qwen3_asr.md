# Qwen3-ASR and ForcedAligner

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `qwen3_asr_0.6b` | `Qwen/Qwen3-ASR-0.6B` | `craft`; 18-layer audio encoder + 28-layer Qwen3 decoder (`8192` context) |
| `qwen3_asr_1.7b` | `Qwen/Qwen3-ASR-1.7B` | `craft`; 24-layer audio encoder + 28-layer Qwen3 decoder (`8192` context) |
| `qwen3_forcedaligner_0.6b` | `Qwen/Qwen3-ForcedAligner-0.6B` | `craft`; 24-layer audio encoder + non-causal single-pass `256` alignment head |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `encoder` | `400`, `800`, `1600`, `3200`, `6400` mel frames | Craft | Windowed Conv2D subsampling stem + bidirectional audio Transformer + multimodal projector |
| `llm` | prefill `256`, decode `1` (`qwen3_asr_*`); single `256` (`qwen3_forcedaligner_0.6b`) | Craft | Qwen3 autoregressive speech-to-text decoder (`8192` KV cache) or bidirectional timestamp classifier (`5000` classes) |

```bash
tiiny-export --model-type qwen3_asr_0.6b --model-dir /models/Qwen3-ASR-0.6B
```

## Model Module Partitioning

- **Runtime-only**: 16 kHz mono WAV loading, 128-bin Whisper-style log-mel extraction, 100-frame windowed Conv2D token counting, smallest-fitting encoder bucket selection (`400..6400`), `<|audio_pad|>` embedding splicing from `token_embedding.safetensors`, KV cache sharing (`prefill` -> `decode`), and token sampling.
- **Native Craft (`encoder`, `llm`)**: full audio tower (including Conv2D stem, windowed self-attention, and projector) and Qwen3 language/alignment model with zero CPU ONNX dependencies.
- **Copied runtime assets**: `token_embedding.safetensors`, tokenizer directory, and `korean_dict_jieba.dict` (packaged for `qwen3_forcedaligner_0.6b`).

## Notes and Limitations

- **Quantization defaults**: both `encoder` and `llm` default to W8A8 (Conv2D stem layers keep native FP16 precision; `llm` KV cache uses `HMFP8`).
- **Audio length**: a single `6400`-frame mel window covers 64 seconds at 10 ms hop; longer recordings can be segmented by the host runtime before splicing into the `8192`-token LLM context.
- **On-device demo**: `python -m tiiny_example.asr.qwen3_asr.demo --model-dir <package> --audio sample.wav`.
