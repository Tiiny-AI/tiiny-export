# Automatic Speech Recognition (ASR)

Select a family page below for supported model types, export stages, bucket profiles, quantization defaults, and runtime contracts. Exporter implementations live under `tiiny_export/exporters/asr/`.

| Family | Model types | Exporter module | Backends | Focus |
|---|---|---|---|---|
| [Qwen3-ASR and ForcedAligner](qwen3_asr.md) | `qwen3_asr_0.6b`, `qwen3_asr_1.7b`, `qwen3_forcedaligner_0.6b` | `asr.qwen3_asr` | `craft` | Multi-bucket audio encoder + Qwen3 autoregressive decoder / bidirectional forced aligner |
| [Whisper Large-v3-Turbo](whisper_large_v3_turbo.md) | `whisper_large_v3_turbo` | `asr.whisper_large_v3_turbo` | `craft` + `cpu_onnx` | 128-mel CPU ONNX conv stem + 32-layer Craft encoder (`1536`) + 4-layer Craft decoder (`256`/`1`) (`transformers >= 4.57.0`) |
| [Fun-ASR-Nano](funasr_nano.md) | `funasr_nano`, `funasr_nano_mlt` | `asr.funasr_nano` | `craft` | SenseVoice LFR+SANM audio encoder (`128..2048`) + Qwen3 text decoder (`256`/`1`) |
| [Parakeet-TDT 0.6B v3](parakeet_tdt.md) | `parakeet_tdt_0.6b_v3` | `asr.parakeet_tdt` | `craft` + `cpu_onnx` | Dynamic CPU ONNX mel frontend + FastConformer encoder (`1001`, `3001`, `6001`) + stateful TDT decoder-joint |
| [MOSS-Transcribe-Diarize](moss_transcribe_diarize.md) | `moss_transcribe_diarize` | `asr.moss_transcribe_diarize` | `craft` + `cpu_onnx` | Whisper conv stem + Whisper/VQAdaptor audio encoder (`256..1536`) + speaker-diarized Qwen3 decoder (`512`/`1`) |
| [Nemotron 3.5 Transcribe 30B-A4B](nemotron3_5_transcribe.md) | `nemotron3_5_transcribe_30b_a4b` | `asr.nemotron3_5_transcribe` | `craft` + `cpu_onnx` | Dual ASR/diarization encoders, speaker fusion, CTC timestamp head, Sortformer diar head, and 52-layer hybrid Mamba-2/MoE/MTP decoder |

## Shared Export Conventions

- Runtime owns 16 kHz mono WAV loading/resampling, spectral feature extraction (unless exported as a `cpu_onnx` mel frontend), bucket selection, right-padding and attention masks, audio-placeholder embedding splicing, KV/recurrent cache sharing, and token decoding.
- All NPU stages compile through `craft/` into unified `<component>/{weights.bin,weights.bin.json}` weight packages and `.ports.json` descriptors.
- All ASR backbones default to verified W8A8 quantization (`nemotron3_5_transcribe_30b_a4b` uses W4A8 on MoE routed experts to fit within 31 GiB unified memory). Use `--weight-bits {4,5,6,7,8}`, `--act-bits {8,16}`, or `--quant-groups` to override precision. See the [CLI Reference](../../reference/cli.md) and [LLM ABI](../common/llm-abi.md).
