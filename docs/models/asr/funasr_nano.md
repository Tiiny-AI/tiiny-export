# Fun-ASR-Nano

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `funasr_nano` | `FunAudioLLM/Fun-ASR-Nano-2512` | `craft`; SenseVoice audio encoder + Qwen3-0.6B decoder |
| `funasr_nano_mlt` | `FunAudioLLM/Fun-ASR-MLT-Nano-2512` | `craft`; multilingual SenseVoice audio encoder + Qwen3-0.6B decoder |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `audio_encoder` | `128`, `256`, `512`, `1024`, `2048` LFR frames | Craft | Sinusoidal positional encoding, 70-layer SANM (FSMN memory block + multi-head self-attention) audio encoder, and 2-layer Transformer audio adaptor |
| `llm` | prefill `256`, decode `1` (`8192` context) | Craft | 28-layer Qwen3 causal language model with QK-RMSNorm and `HMFP8` KV cache |

```bash
tiiny-export --model-type funasr_nano --model-dir /models/Fun-ASR-Nano-2512
```

## Model Module Partitioning

- **Runtime-only**: 16 kHz mono WAV loading, 80-bin Kaldi Hamming FBank extraction (`25` ms window, `10` ms shift, pre-emphasis `0.97`), LFR stacking/subsampling (`m=7, n=6` -> `560`-d frames), bucket padding + masks (`encoder_att_mask`, `fsmn_valid_mask`, `adaptor_att_mask`), ChatML prompt construction with `<|startofspeech|>` / `<|endofspeech|>` audio splicing, and token decoding.
- **Native Craft (`audio_encoder`, `llm`)**: full SANM encoder + adaptor and Qwen3 text decoder compiled natively with zero CPU ONNX stages. `CraftWeightResolver` reads FunASR `model.pt` (`torch.load(..., weights_only=True)`) and embedded `Qwen3-0.6B/` safetensors non-destructively.
- **Copied runtime assets**: `token_embedding.safetensors` and Qwen3 tokenizer directory.

## Notes and Limitations

- **Quantization defaults**: both `audio_encoder` and `llm` default to W8A8 (`HMFP8` KV cache on `llm`; 11-tap depthwise FSMN memory convolutions retain FP16 precision).
- **Audio length**: `2048` LFR frames (`60` ms per LFR frame) cover ~122.8 seconds of speech in a single encoder pass.
- **On-device demo**: `python -m tiiny_example.asr.funasr_nano.demo --model-dir <package> --audio sample.wav`.
