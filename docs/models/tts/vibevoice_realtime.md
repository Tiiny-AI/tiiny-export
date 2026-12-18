# VibeVoice Realtime 0.5B

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `vibevoice_realtime_0.5b` | `microsoft/VibeVoice-Realtime-0.5B` | `transformers >= 4.57.6`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_model` | `5`, `1` tokens (`4096` context) | Craft | Upper Qwen2 text encoder updating text KV caches on 5-token streaming text windows |
| `tts_model` | `5`, `1`, `16`, dual-CFG `cfg2` (`4096` context) | Craft | Interleaved TTS Qwen2 decoder consuming text hidden states + acoustic feedback and predicting EOS + diffusion conditioning |
| `diffusion_sampler` | `5` steps | Craft | Fused 5-step DPM-Solver++ CFG diffusion head predicting 64-d acoustic latents |
| `acoustic_connector` | `1` frame | Craft | 2-layer MLP projecting 64-d acoustic latents into TTS LM hidden space |
| `acoustic_decoder` | `1` frame -> `3200` samples | Craft | Stateful streaming causal conv decoder synthesizing 24 kHz PCM chunks |
| `text_tokenization`, `voice_cache_initialization`, `text_speech_window_scheduling`, `diffusion_noise_sampling`, `speech_latent_scaling`, `streaming_audio_output` | runtime-only | runtime | Pre-baked voice KV/hidden cache loading, 5:30 interleaved text/speech window scheduling, Gaussian noise generation, and streaming PCM assembly |

```bash
tiiny-export --model-type vibevoice_realtime_0.5b \
  --model-dir /models/VibeVoice-Realtime-0.5B
```

## Model Module Partitioning

- **Runtime-only**: loads pre-baked `.safetensors` voice prompt caches (`voices/*.safetensors`, quantized to `HMFP8` KV layout when `cache_hmfp=True`), schedules interleaved 5-token text windows and 30-frame speech windows, samples initial diffusion noise, applies latent scale/bias, and concatenates 3200-sample 24 kHz audio frames.
- **Native Craft**: all 5 neural stages (`text_model`, `tts_model`, `diffusion_sampler`, `acoustic_connector`, `acoustic_decoder`) run on NPU with shared/persistent device KV and streaming convolution caches.
- **Copied runtime assets**: `embed_tokens.safetensors`, converted `voices/<speaker>.safetensors` prompt caches, and Qwen2 tokenizer files.

## Notes and Limitations

- **Quantization defaults**: all Craft components default to W8A16 (`HMFP8` KV caches for `text_model`, `tts_model`, and exported `voices/*.safetensors` prompt caches).
- **Pre-baked voices**: voice cloning uses pre-computed speaker prompt cache `.pt` files from the checkpoint (`voices/`), converted at export time into safe `.safetensors` assets with zero `torch.load` at runtime.
- **On-device demo**: `python -m tiiny_example.tts.vibevoice_realtime.demo --model-dir <package> --text "..." --output out.wav`.
