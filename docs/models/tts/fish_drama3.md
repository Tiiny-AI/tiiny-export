# Fish Audio Drama 3

## Supported Model Types

| Model type | Default model | Version and resource constraints |
|---|---|---|
| `fish_drama3` | `fishaudio/drama-3` | The exporter requires `transformers >= 5.0.0`, the sharded checkpoint, `config.json`, `tokenizer.json` and the separate Fish `codec.pth`. |

## Submodules and Full Export Command

| Stage | Bucket or profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `llm` | 256 and 1 rows | Craft | Prefill the hybrid backbone and predict the next semantic token |
| `mtp` | 256 and 1 rows for each of `mtp_1` through `mtp_9` | Craft | Fill the temporal caches and predict nine residual codes in order |
| `codec` | `codec_encoder` with 64 frames and `codec_decoder` with 8 frames | Craft | Encode reference PCM and decode ten codebooks at 44.1 kHz |
| Host | `prompt`, `embedding`, `sampling`, `generation`, `audio` | runtime | Manage requests, prompts, feedback, sampling, caches and waveform assembly |

```bash
tiiny-export --model-type fish_drama3 --model-dir /path/to/drama-3 \
  --codec-dir /path/to/s2-pro --context-length 10K --max-concurrent 1
```

The three build groups publish 22 graphs in total. Each group shares one weight package. The [configuration builder](../../../tiiny_export/exporters/tts/fish_drama3/config_builder.py) reads graph paths, port descriptors, weight manifests and lookup tables from the artifact registry. Packaging requires all three groups.

## Model Module Partitioning

- The [backbone](../../../tiiny_export/exporters/tts/fish_drama3/craft/model.py) has 40 layers. The [weight resolver](../../../tiiny_export/exporters/tts/fish_drama3/craft/weights.py) applies the FP32 inverse scales to individual 128 × 128 FP8 expert blocks before SSFP quantization.
- The [audio tower](../../../tiiny_export/exporters/tts/fish_drama3/craft/mtp.py) groups four shared layers with the first residual predictor. Each subsequent graph handles one residual predictor. Prefill skips the output heads.
- The [codec](../../../tiiny_export/exporters/tts/fish_drama3/craft/codec.py) contains the encoder, decoder, DAC and RVQ. The [graph builder](../../../tiiny_export/exporters/tts/fish_drama3/craft/graph.py) connects these blocks and defines their ports. The runtime pads the last block, tracks absolute positions and rotates convolution state.
- The runtime reads `tokenizer/tokenizer.json`, `token_embedding.safetensors` and `codebook_embeddings.safetensors`. The two lookup tables use FP16. The host builds prompts, fuses codebook embeddings, samples tokens and retains completed turns. There are no CPU ONNX stages.

## Notes and Limitations

- An explicit `--codec-dir` must contain `codec.pth`. Otherwise the exporter checks the model directory followed by its sibling `s2-pro` directory.
- The default and maximum context is 10,240 rows. Shorter contexts must be positive multiples of 256. Prompt rows are limited to 8,192 and must leave room for generation. Codec limits are 8,192 frames per recording and 32,768 per decoded sequence. One frame represents 2,048 samples.
- The backbone and MTP default to W4A8 with HMFP8 attention caches. GDN states use FP16. `--int8` or `--weight-bits 8` selects W8. Supported weight groups are `attention`, `ffn` (alias `mlp`) and backbone-only `moe`. The codec uses W8A8 with FP16 sliding caches, except for the waveform decoder convolutions, which use W8A16.
- See the [TiinyExample demo](../../../tiiny_export/vendor/tiiny_example/tiiny_example/tts/fish_drama3/README.md).

### XH2 performance

On HMM XH2, the 10K package synthesized **12.40 s of audio in 27.35 s** (RTF **2.21**). This workload runs slower than real time.

The test used a two-speaker Mandarin dialogue with pre-encoded voice references, 609 prompt rows, batch size 1, one PyTorch CPU thread, default sampling and seed 42. The backbone and nine MTP stages used W4A8, HMFP8 KV caches and 256/1 prefill/decode buckets. The MoE router subtracted 4.0 before softmax.

| Metric | Median of 3 runs |
|---|---:|
| Backbone prefill only | 1.066 s (571 prompt rows/s) |
| Full prefill including MTP | 1.329 s (458 prompt rows/s) |
| Time to first complete 10-codebook frame | 1.559 s |
| Backbone decode graph only, including transfers and synchronization | 38.26 ms/token (26.14 tokens/s) |
| Decode including MTP and sampling | 94.38 ms/frame (10.60 frames/s) |
| DAC decode for 267 frames | 0.667 s |
| Request to PCM | 27.35 s |
| Real-time factor (wall time / audio duration) | 2.21 |

After one 16-frame warm-up, all three runs produced identical codes and stopped at EOS. Request time ranged from 27.05 to 27.55 s. Timing includes prompt preparation, cache reset, generation and DAC decoding. It excludes model loading, reference encoding and file I/O. First-frame timing ends when the first set of codes is ready, before PCM decoding. Each run averages the time per decode step from the first complete frame through EOS, including all nine MTP predictions per step. The table reports the median of those averages. Some timings overlap.
