# Text-to-Speech (TTS)

Select a family page below for supported model types, export stages, bucket profiles, quantization defaults, and runtime contracts. Exporter implementations live under `tiiny_export/exporters/tts/`.

| Family | Model types | Exporter module | Backends | Focus |
|---|---|---|---|---|
| [Fish Audio Drama 3](fish_drama3.md) | `fish_drama3` | `tts.fish_drama3` | `craft` | Hybrid MoE backbone, Codebook-MTP and streaming DAC codec (`transformers >= 5.0.0`) |
| [OmniVoice](omnivoice.md) | `omnivoice` | `tts.omnivoice` | `craft` + `cpu_onnx` | Masked generative Qwen3 denoiser + DAC codec head/tail + reference audio encoder (`transformers == 5.3.0`) |
| [Qwen3-TTS](qwen3_tts.md) | `qwen3_tts_0.6b_base`, `qwen3_tts_1.7b_base`, `qwen3_tts_1.7b_voice_design`, `qwen3_tts_0.6b_custom_voice`, `qwen3_tts_1.7b_custom_voice` | `tts.qwen3_tts` | `craft` (+ `cpu_onnx` on Base) | 12 Hz multi-codebook talker, codec predictor, streaming RVQ decoder, and vocoder (`transformers == 4.57.6`) |
| [CosyVoice3 RL](cosyvoice3.md) | `cosyvoice3_0.5b_rl` | `tts.cosyvoice3` | `craft` + `cpu_onnx` | Qwen2 RL speech-token LM, multi-bucket 10-step CFG flow DiT, and causal HiFT vocoder (`transformers >= 4.57.6`) |
| [VibeVoice 1.5B](vibevoice.md) | `vibevoice_1.5b` | `tts.vibevoice` | `craft` | Qwen2 LM with dual-CFG stage, 20-step diffusion sampler, and stateful streaming acoustic codec (`transformers >= 5.5.0`) |
| [VibeVoice Realtime 0.5B](vibevoice_realtime.md) | `vibevoice_realtime_0.5b` | `tts.vibevoice.realtime` | `craft` | Interleaved streaming text/TTS LM with pre-baked HMFP8 voice prompts, 5-step diffusion sampler, and acoustic decoder (`transformers >= 4.57.6`) |
| [VoxCPM2](voxcpm2.md) | `voxcpm2` | `tts.voxcpm2` | `craft` | Dual MiniCPM4 base/residual LM, local feature encoder, fused CFG DiT, and causal AudioVAE v2 |

## Shared Export Conventions

- Runtime owns prompt formatting, text tokenization, sampling schedules, reference-audio resampling/windowing, KV and streaming convolution state rotation, and final WAV assembly.
- Native Craft components compile declared buckets into HMM bundles with `.ports.json` descriptors and unified `<component>/{weights.bin,weights.bin.json}` manifests.
- Verified production precision defaults (W8A8 / W8A16 per component) apply automatically; `--weight-bits {4,5,6,7,8}`, `--act-bits {8,16}`, and `--quant-groups` override global or group bit-widths when needed. See the [CLI Reference](../../reference/cli.md) and [LLM ABI](../common/llm-abi.md).
