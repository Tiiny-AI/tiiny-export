# Nemotron 3.5 Transcribe 30B-A4B

## Supported Model Types

| Model type | Default model | Version/resource constraint |
|---|---|---|
| `nemotron3_5_transcribe_30b_a4b` | `nvidia/Nemotron-3.5-Transcribe-30B-A4B` | Standalone safetensors loader (no NeMo dependency); `craft`; ~20 GB packaged size |

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `asr_encoder` | `64`, `128`, `256`, `384`, `640` 8x-stacked frames | Craft | Pre-encode linear/LayerNorm + 32 ASR Conformer/Transformer layers (`1280`-d) |
| `diar_encoder` | `64`, `128`, `256`, `384` 8x-stacked frames | Craft | Pre-encode linear/LayerNorm + 31 Sortformer speaker diarization layers (`512`-d) |
| `diar_streaming` | `256`, `512`, `896` packed frames | Craft | Streaming Sortformer encoder with learned-silence replacement (`silence_mask`) |
| `diar_head` | `dynamic` (`[1, N, 512]` -> `[1, N, 8]`) | CPU ONNX | FP32 Sortformer subpixel-upsampled 8-speaker activity probability head |
| `fusion` | `64`, `128`, `256`, `384`, `512` frames | Craft | ASR LayerNorm, speaker-kernel infusion addition, and linear projection to `2688`-d LLM embeddings |
| `timestamp_head` | `64`, `128`, `256`, `384`, `640` ASR frames | Craft | 2x upsampling + 2 padded-RoPE Transformer layers + CTC classifier (`23863` padded to `23872`) |
| `llm` | prefill `256`, MTP verify `2` (`65536` context) | Craft | 52-layer hybrid Mamba-2 / GQA Attention / Sparse-MoE decoder with fused 1-token Multi-Token Prediction (MTP) draft + 2-token verification |
| `request` | runtime-only | runtime | 16 kHz STFT/log-mel frontend, speaker activity thresholding/LayerNorm/infusion, prompt splicing (`audio_token_id=131072`), and speculative MTP verification |

```bash
tiiny-export --model-type nemotron3_5_transcribe_30b_a4b \
  --model-dir /models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --max-concurrent 1
```

## Model Module Partitioning

- **Runtime-only (`request`)**: 16 kHz mono STFT/128-mel extraction (`audio_runtime.safetensors`, normalized per-bin before padding for `asr_encoder`, unnormalized for `diar_encoder`), 8-frame feature stacking (`1024`-d), speaker infusion from `diar_head` probabilities, `<|audio|>` (`131072`) embedding replacement from `token_embedding.safetensors`, 1:1 physical cache sharing (`past_key_cache_*`, `past_value_cache_*`, `conv_state_*`, `ssm_state_*`), and zero-copy device buffer rotation on MTP accept/reject.
- **Native Craft (`asr_encoder`, `diar_encoder`, `diar_streaming`, `fusion`, `timestamp_head`, `llm`)**: 24 static Craft graphs across 6 weight packages (`<component>/weights.bin.json`).
- **CPU ONNX (`diar_head`)**: dynamic FP32 Sortformer speaker head.
- **Copied runtime assets**: `token_embedding.safetensors`, `audio_runtime.safetensors`, `timestamp_config.json`, `alignment_tokenizer/`, main tokenizer directory (`processor_config.json`, `chat_template.jinja`), `transcribe_runtime.py`, `LICENSE.nemo.txt`, and `NOTICE.transcribe.txt`.

## Notes and Limitations

- **Quantization defaults**: audio encoders, `fusion`, `timestamp_head`, and LLM Mamba-2 / Attention / shared experts / `lm_head` default to W8A8, while LLM MoE routed experts default to **W4A8 (`moe_bits=4`)** (`--quant-groups moe=4,...`) so the full 30B-A4B package fits comfortably within 31 GiB unified memory.
- **31 GiB unified memory execution**: open `verify` with `dummy_all_caches=True`, share all 60 KV + Mamba state buffers from `prefill` by physical port name, and scope audio encoder weight packages via `installed_weights` before LLM decoding.
- **On-device demo**: `python -m tiiny_example.asr.nemotron3_5_transcribe.demo --model-dir <package> --audio sample.wav`.
