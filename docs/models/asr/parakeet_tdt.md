# Parakeet-TDT 0.6B v3

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `parakeet_tdt_0.6b_v3` | `nvidia/parakeet-tdt-0.6b-v3` | Standalone `.nemo` / safetensors loader (no NeMo runtime dependency); `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `mel_frontend` | dynamic waveform length | CPU ONNX | Pre-emphasis, STFT, 128-bin log-mel filterbank, and per-feature normalization returning `mel` and `mel_valid` mask |
| `encoder` | `1001`, `3001`, `6001` mel frames (`128`, `384`, `768` 64-aligned encoded slots) | Craft | Conv2D 8x subsampling + 24-layer RelPos FastConformer encoder |
| `decoder_joint` | `__default__` (single TDT step) | Craft | 2-layer LSTM prediction network + joint network emitting vocabulary + TDT duration (`0..4`) logits |
| `runtime_assets` | runtime-only | runtime | Prediction-network token embedding table (`decoder_embed.safetensors`) and SentencePiece vocabulary (`vocab.json`, `tokenizer.model`) |

```bash
tiiny-export --model-type parakeet_tdt_0.6b_v3 \
  --model-dir /models/parakeet-tdt-0.6b-v3
```

## Model Module Partitioning

- **Runtime-only**: 16 kHz mono WAV loading, calling `mel_frontend` ONNX, selecting the smallest `encoder` bucket (`1001`, `3001`, `6001` mel frames -> ~10 s, 30 s, 60 s), constructing Conv subsampling masks + RelPos slice indices, and running the stateful TDT greedy frame-skipping loop over `decoder_joint`.
- **Native Craft (`encoder`, `decoder_joint`)**: FastConformer-XXL/0.6B encoder and single-step LSTM+Joint network compiled natively from `.nemo` / safetensors checkpoint weights.
- **CPU ONNX (`mel_frontend`)**: deterministic FP32 NeMo-compatible spectral frontend.
- **Copied runtime assets**: `assets/decoder_embed.safetensors`, `assets/vocab.json`, and `assets/tokenizer.model`.

## Notes and Limitations

- **Quantization defaults**: `encoder` and `decoder_joint` Linear projections default to W8A8; depthwise Conformer convolutions keep FP16 precision.
- **TDT decoding**: on blank predictions (`blank_id`), the decoder state (`h`, `c`) is preserved without update while the time pointer advances by `max(1, duration)`; on non-blank tokens, `(h, c)` updates and time advances by `duration` (`0..4`, guarded against zero-advance loops via `max_symbols_per_step`).
- **On-device demo**: `python -m tiiny_example.asr.parakeet_tdt.demo --model-dir <package> --audio sample.wav`.
