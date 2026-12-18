# VoxCPM2

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `voxcpm2` | `openbmb/VoxCPM2` | No `transformers` version pin (loads safetensors + tokenizer directly); `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_llm_base_lm` | prefill `256`, decode `1` (`8192` context) | Craft | 28-layer MiniCPM4 base autoregressive LM + FSQ input projection |
| `text_llm_residual_lm` | prefill `256`, decode `1` (`8192` context) | Craft | 8-layer MiniCPM4 residual acoustic LM conditioned on base FSQ + local audio features |
| `feat_encoder` | `1`, `16`, `64` patches | Craft | 12-layer bidirectional MiniCPM4 local patch feature encoder |
| `dit` | `__default__` | Craft | 12-layer conditional flow-matching LocDiT step + CFG preparation |
| `audio_vae_encoder` | `__default__` (`16`-patch chunk) | Craft | Stateful causal AudioVAE v2 encoder mapping 16 kHz/44.1 kHz reference audio to latent patches |
| `audio_vae_decoder` | `__default__` (`32`-latent chunk) | Craft | Stateful causal AudioVAE v2 decoder synthesizing 44.1 kHz PCM waveform chunks |
| `fsq_readout` | runtime-only | runtime | Finite Scalar Quantization (`fsq_readout.safetensors`) readout, stop-head decision, Euler ODE solver loop, and streaming VAE cache rotation |

```bash
tiiny-export --model-type voxcpm2 --model-dir /models/VoxCPM2
```

## Model Module Partitioning

- **Runtime-only (`fsq_readout`)**: text tokenization, `base_lm_token_embedding.safetensors` lookup, FSQ quantization + stop-token readout (`fsq_readout.safetensors`), Euler CFG ODE integration across `dit` steps, and streaming causal convolution state management for `audio_vae_encoder` / `audio_vae_decoder`.
- **Native Craft**: all 6 neural components (`text_llm_base_lm`, `text_llm_residual_lm`, `feat_encoder`, `dit`, `audio_vae_encoder`, `audio_vae_decoder`) compile as native Craft bundles with zero CPU ONNX stages.
- **Copied runtime assets**: `base_lm_token_embedding.safetensors`, `fsq_readout.safetensors`, and tokenizer files.

## Notes and Limitations

- **Quantization defaults**: `text_llm_base_lm` and `text_llm_residual_lm` prefill (`256`) use W8A8 while decode (`1`), `feat_encoder`, `dit`, `audio_vae_encoder`, and `audio_vae_decoder` default to W8A16 (with native 16-bit channelwise convolution on `VoxCPM2ResidualUnitStage.conv1` and `HMFP8` KV caches on both LMs).
- **Sample rate**: `audio_vae_decoder` outputs 44.1 kHz mono audio; reference prompts for voice cloning are resampled on the host before streaming through `audio_vae_encoder`.
- **On-device demo**: `python -m tiiny_example.tts.voxcpm2.demo --model-dir <package> --text "..." --output out.wav`.
