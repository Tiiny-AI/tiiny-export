# MOSS-Transcribe-Diarize

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `moss_transcribe_diarize` | `OpenMOSS-Team/MOSS-Transcribe-Diarize` | `craft`; Whisper audio tower + VQAdaptor + 28-layer Qwen3 decoder |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `encoder_conv` | fixed `[1, 128, 3000]` log-mel | CPU ONNX | Two FP32 Whisper `Conv1d` + GELU layers returning `[1, 1500, 1280]` |
| `encoder_transformer` | `256`, `512`, `1024`, `1536` positions | Craft | Positional embedding addition, 32 Whisper encoder layers, 4-frame temporal merge, and 2-layer MLP projector (`-> [1, B/4, 2048]`) |
| `llm` | prefill `512`, decode `1` (`16384` context) | Craft | 28-layer Qwen3 causal decoder with QK-RMSNorm emitting timestamped speaker-diarized transcripts |

```bash
tiiny-export --model-type moss_transcribe_diarize \
  --model-dir /models/MOSS-Transcribe-Diarize
```

## Model Module Partitioning

- **Runtime-only**: 16 kHz mono WAV loading, 30-second (`3000`-frame) 128-bin Whisper log-mel extraction, `encoder_conv` execution, selecting the smallest `encoder_transformer` bucket (`256`, `512`, `1024`, `1536`) covering `valid_conv_frames`, additive attention mask construction, splicing projected audio tokens (`valid_conv_frames // 4`) into `<|audio_pad|>` slots via `token_embedding.safetensors`, and autoregressive decoding.
- **Native Craft (`encoder_transformer`, `llm`)**: multi-bucket Whisper Transformer + 4-frame merge projector and Qwen3 language model sharing on-device `HMFP8` KV caches.
- **CPU ONNX (`encoder_conv`)**: FP32 1-D convolution stem (`moss_audio_conv_cpu_export.py`).
- **Copied runtime assets**: `token_embedding.safetensors` and Qwen2/Qwen3 tokenizer files.

## Notes and Limitations

- **Quantization defaults**: both `encoder_transformer` and `llm` default to W8A8 (`HMFP8` KV cache on `llm`).
- **Positional table padding**: for the `1536` bucket, the first `1500` learned Whisper positional rows are preserved verbatim and trailing `36` padding rows are zeroed and masked out at runtime.
- **On-device demo**: `python -m tiiny_example.asr.moss_transcribe_diarize.demo --model-dir <package> --audio sample.wav`.
