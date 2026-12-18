# CosyVoice3 RL

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `cosyvoice3_0.5b_rl` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | `transformers >= 4.57.6`; `craft` |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `language` | prefill `256`, decode `1` (`4096` context) | Craft | Qwen2 RL speech-token language model generating discrete speech tokens |
| `flow` | `64`, `128`, `256`, `512`, `1024`, `2048` mel frames | Craft | Fused 10-step Euler CFG conditional flow-matching DiT mapping speech tokens + reference prompt to 80-bin mel spectrograms |
| `hift` | `64` mel frames (windowed with left/right context) | Craft | Neural source-filter HiFT vocoder mapping mel + harmonic source to complex STFT spectrum |
| `f0_predictor`, `speaker_encoder`, `speech_tokenizer`, `conditioning` | dynamic | CPU ONNX | ConvRNN F0 predictor, CAM++ speaker embedding extractor, SenseVoice speech tokenizer, and flow length/prompt conditioning |
| `rl_embeddings_and_tokenizer`, `text_tokenization_and_prompting`, `ras_sampling`, `language_mask_rope_cache`, `reference_audio_preprocessing`, `flow_noise_and_conditioning`, `f0_fp64_and_nsf`, `source_stft_and_waveform_istft`, `audio_scheduling_and_trimming` | runtime-only | runtime | Prompt assembly, RAS repetition-aware sampling, reference audio STFT/FBank extraction, FP64 harmonic phase excitation, and ISTFT overlap-add |

```bash
tiiny-export --model-type cosyvoice3_0.5b_rl \
  --model-dir /models/Fun-CosyVoice3-0.5B-2512
```

## Model Module Partitioning

- **Runtime-only**: text normalization/tokenization, RAS speech-token sampling, reference audio resampling (16 kHz / 24 kHz) and mel/FBank extraction, Gaussian noise initialization for `flow`, FP64 harmonic sine excitation + 9-bin STFT for `hift`, and final ISTFT waveform reconstruction at 24 kHz.
- **Native Craft (`language`, `flow`, `hift`)**: autoregressive Qwen2 RL speech LM (`craft/language.py`), 10-step fused CFG DiT (`craft/flow.py`), and 64-frame causal HiFT generator (`craft/hift.py`).
- **CPU ONNX (`f0_predictor`, `speaker_encoder`, `speech_tokenizer`, `conditioning`)**: reference prompt speaker/token extraction (`campplus.onnx`, `speech_tokenizer_v3.onnx` copied/adapted from checkpoint) plus dynamic `conditioning` and `f0_predictor` helpers.
- **Copied runtime assets**: text/speech embedding tables (`.safetensors`), HiFT harmonic source filter weights (`hift_runtime.safetensors`), and Qwen2 tokenizer files.

## Notes and Limitations

- **Quantization defaults**: `language` defaults to W8A16 (`HMFP8` KV cache), `flow` defaults to W8A8 across all 6 mel buckets (`64..2048`), and `hift` uses W8A16 on the main upsampling backbone and W8A8 on secondary `source_down`/`source_res` branches.
- **Duration ceiling**: total prompt + generated mel length per utterance is bounded by the `2048`-frame `flow` bucket (~23.8 s at 24 kHz / hop 256).
- **On-device demo**: `python -m tiiny_example.tts.cosyvoice3.demo --model-dir <package> --text "..." --ref-audio ref.wav --ref-text "..." --output out.wav`.
