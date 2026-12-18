# OmniVoice

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `omnivoice` | `k2-fsa/OmniVoice` | `transformers == 5.3.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `denoiser` | `64`, `128`, `256`, `512`, `768`, `1024` positions (2 CFG rows) | Craft | Single Qwen3 masked-diffusion denoiser step with merged CFG, candidate IDs, confidence, and raw logits |
| `codec_head` | `32`, `64`, `128` codec frames | Craft | RVQ codebook projections, `fc2`, initial convolution, and the first two DAC upsampling blocks |
| `codec_tail` | `1280` intermediate frames | Craft | Remaining three DAC upsampling blocks and final 24 kHz waveform projection |
| `reference_audio_encoder` | dynamic waveform length | CPU ONNX | FP32 Higgs reference audio encoder (`audio_tokenizer_encoder.onnx`) for voice cloning |
| `text_and_sampling` | runtime-only | runtime | Prompt serialization, tokenization, duration/chunk planning, FP32 embeddings, and iterative unmasking schedule |

```bash
tiiny-export --model-type omnivoice --model-dir /models/OmniVoice
```

## Model Module Partitioning

- **Runtime-only (`text_and_sampling`)**: prompt construction, tokenization, duration estimation, iterative confidence-based token unmasking, and chunk stitching across `codec_head` / `codec_tail` windows.
- **Native Craft (`denoiser`, `codec_head`, `codec_tail`)**: bidirectional Qwen3 denoiser backbone (`craft/denoiser.py`) and split DAC waveform decoder (`craft/codec.py`).
- **CPU ONNX (`reference_audio_encoder`)**: `audio_tokenizer_encoder.onnx` mapping reference audio (`audio_24k`, `audio_16k`) to discrete `audio_codes` for zero-shot voice cloning.
- **Copied runtime assets**: `embeddings.safetensors`, `codebooks.safetensors`, `model_config.json`, `codec_config.json`, `audio_tokenizer_encoder.onnx`, tokenizer assets, and `audio_tokenizer/` configuration files.

## Notes and Limitations

- **Quantization defaults**: `denoiser` Transformer projections default to W8A8 with W8A16 `audio_heads`; `codec_head` and `codec_tail` default to W8A16. Override globally with `--weight-bits` / `--act-bits` or per group with `--quant-groups`.
- **Sequence capacity**: combined prompt, reference acoustic tokens, and target acoustic frames must fit within the `1024`-position `denoiser` bucket.
- **On-device demo**: `python -m tiiny_example.tts.omnivoice.demo --model-dir <package> --text "..." --output out.wav`.
