# VibeVoice 1.5B

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `vibevoice_1.5b` | `microsoft/VibeVoice-1.5B` | `transformers >= 5.5.0`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `language_model` | prefill `256`, `128`, `64`, decode `1`, dual-CFG `cfg2` (`4096` context) | Craft | Qwen2 backbone predicting speech control tokens and conditioning states (with 2-row positive/negative CFG decode profile) |
| `diffusion_sampler` | `20` steps | Craft | Fused 20-step DPM-Solver++ CFG diffusion head predicting 64-d acoustic latents |
| `acoustic_connector` | `1` frame | Craft | MLP connector projecting 64-d acoustic latents into LM hidden space |
| `acoustic_tokenizer.encoder` | `1` frame (`3200` samples @ 24 kHz) | Craft | Stateful streaming causal convolution encoder for reference voice cloning |
| `speech_feedback` | `1` frame (`3200` samples @ 24 kHz) | Craft | Stateful streaming semantic tokenizer + acoustic/semantic feedback merger |
| `acoustic_tokenizer.decoder` | `1` frame -> `3200` samples | Craft | Stateful streaming causal transpose-conv decoder generating 24 kHz PCM audio |
| `text_tokenization`, `audio_preprocessing`, `speech_latent_scaling`, `diffusion_noise_sampling`, `token_sampling`, `mask_rope_cache`, `audio_chunk_scheduling` | runtime-only | runtime | Multi-speaker script formatting, Gaussian noise sampling, latent scaling/biasing, and streaming conv/KV cache management |

```bash
tiiny-export --model-type vibevoice_1.5b --model-dir /models/VibeVoice-1.5B
```

## Model Module Partitioning

- **Runtime-only**: speaker-tagged prompt construction, token embedding lookup, positive/negative dual-CFG KV cache coordination, Gaussian initial noise and DPM-Solver++ schedule tables, latent scale/bias application, and streaming convolution state persistence across 3200-sample (7.5 Hz @ 24 kHz) frames.
- **Native Craft**: all 6 neural stages (`language_model`, `diffusion_sampler`, `acoustic_connector`, `acoustic_tokenizer.encoder`, `speech_feedback`, `acoustic_tokenizer.decoder`) compile natively through `craft/` with zero CPU ONNX stages.
- **Copied runtime assets**: `embed_tokens.safetensors`, latent scaling metadata in `config.json`, and Qwen2 tokenizer files.

## Notes and Limitations

- **Quantization defaults**: all Craft components default to W8A16 (with native 16-bit depthwise/streaming convolutions in `VibeVoiceStreamingConvStage` and `HMFP8` KV caches on `language_model`).
- **Dual-CFG KV caches**: positive and negative conditioning streams maintain separate `4096`-token KV caches driven together through the `cfg2` decode profile during speech-latent generation.
- **On-device demo**: `python -m tiiny_example.tts.vibevoice.demo --model-dir <package> --text "..." --ref-audio ref.wav --output out.wav`.
