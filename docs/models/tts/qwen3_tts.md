# Qwen3-TTS

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `qwen3_tts_0.6b_base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `transformers == 4.57.6`; voice cloning (+ reference encoder); `craft` |
| `qwen3_tts_1.7b_base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `transformers == 4.57.6`; voice cloning (+ reference encoder, `support_instruct=true`); `craft` |
| `qwen3_tts_1.7b_voice_design` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `transformers == 4.57.6`; text-described voice design (`support_instruct=true`); `craft` |
| `qwen3_tts_0.6b_custom_voice` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `transformers == 4.57.6`; preset speakers; `craft` |
| `qwen3_tts_1.7b_custom_voice` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `transformers == 4.57.6`; preset speakers (`support_instruct=true`); `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `talker` | prefill `256`, decode `1` (`8192` context) | Craft | 28-layer Qwen3 autoregressive talker generating codebook-0 logits and hidden states |
| `codec_predictor` | `__default__` (merged prefill + 15-step AR) | Craft | 5-layer multi-codebook predictor generating residual codebooks `1..15` per 12 Hz frame |
| `tokenizer_decoder` | `16` codec frames (`2048`-frame cache) | Craft | RVQ input projections, pre-conv, 8-layer sliding-window Transformer, and 2x/2x streaming upsampler |
| `tokenizer_decoder_postprocessor` | `__default__` (`96` feature frames) | Craft | Causal ConvNeXt/vocoder upsampling stack producing 24 kHz PCM waveform chunks |
| `tokenizer_encoder` | `__default__` (Base variants only) | Craft | Mimi Transformer reference-audio encoder (`2048`-frame context) |
| `tokenizer_encoder_cpu`, `tokenizer_encoder_head_cpu`, `speaker_embedding_cpu` | dynamic (Base variants only) | CPU ONNX | Reference waveform conv stem, RVQ quantization head, and ECAPA-TDNN speaker embedding extractor |

```bash
tiiny-export --model-type qwen3_tts_1.7b_custom_voice \
  --model-dir /models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

## Model Module Partitioning

- **Runtime-only**: chat/speaker/instruction prompt assembly, dual text+codec embedding sum, top-k/top-p token sampling, `talker` KV cache management, and streaming state rotation across 16-frame `tokenizer_decoder` and 96-frame `tokenizer_decoder_postprocessor` windows.
- **Native Craft**: `talker`, `codec_predictor`, `tokenizer_decoder`, `tokenizer_decoder_postprocessor`, and (on `*_base` types) `tokenizer_encoder`.
- **CPU ONNX (`*_base` types only)**: `tokenizer_encoder_cpu`, `tokenizer_encoder_head_cpu`, and `speaker_embedding_cpu` for reference-audio conditioning.
- **Copied runtime assets**: `proj_embedding.safetensors`, `codec_embedding.safetensors`, `codec_predictor_embedding.safetensors`, `speech_embedding_first.safetensors`, `speech_embedding_rest.safetensors`, speaker tables (CustomVoice), and tokenizer files (override source path with `--tokenizer-dir` if stored separately).

## Notes and Limitations

- **Quantization defaults**: all Craft stages default to W8A16 (with native 16-bit depthwise convolution in `StreamingUpsampleStage.dw_conv`) and `HMFP8` KV cache for `talker`.
- **Context & streaming**: `talker` supports up to `8192` tokens; `tokenizer_decoder` streams 16 codec frames per call with overlap-trimmed vocoder postprocessing at 24 kHz.
- **On-device demo**: `python -m tiiny_example.tts.qwen3_tts.demo --model-dir <package> --text "..." --output out.wav`.
