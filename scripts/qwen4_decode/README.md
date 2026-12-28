# Qwen4 Fable5 one-token decoder

These scripts build a faster decoder for the 256K Fable5 export. The decoder makes one new token per call. It keeps all 40 layers, the original expert routing, the per-layer embedding (PLE), the 262,144-token context and the full vocabulary scores. The original prefill, image encoder, sampler and model files stay the same. The scripts do not include the training checkpoint or the 19 GB compiled language weights.

## What changes

- **Graph.** `build_shortlist.py` compiles the one-token graph at optimization level 3 (O3). The output head returns all 248,320 scores. It also returns the 32 highest scores and their token IDs, computed on the NPU.
- **Weights.** The linker in `layouts.py` reuses the weights of the installed model. It checks byte layouts on three fixed inputs and the source hashes before it moves any weight block. It stops if a weight would need a new conversion.
- **Host work.** `decode.py` reuses the position, length and mask buffers. It reads the token embedding directly and reads the PLE table for one token at a time.
- **State on the NPU.** `fast_decode.py` switches between two sessions that share the same weights. Each session reads the other's recurrent and PLE outputs directly on the NPU. This removes 60 recurrent buffer copies and a 144 KiB PLE copy in each direction per step. Each request still starts with the original prefill.
- **Sampling.** The fast read of 32 candidates is used only when these settings hold:
  - temperature from 0.01 to 5
  - top-k from 1 to 20
  - top-p strictly between 0 and 1
  - min-p 0, neutral penalties and no thinking budget

  The original sampler draws once. The runtime then maps the drawn index back to the vocabulary ID. Greedy decoding, other settings, malformed output and ties near the top-p cut all use the full scores.

## Build on the Mac or Colab

Make a root directory with three inputs:

| Path | Input |
|---|---|
| `origin/config.json` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) configuration |
| `current/model/` | [Fable5 256K](https://huggingface.co/muslimanim/Qwen4-35B-A3B-Fable5-Uncensored-Tiiny-256K/tree/e727c87ce1469cc8d81912246784d221efe4388c) export. The builder reads `config.json`, `llm/weights.bin.json` and `llm/ports/`. |
| `server-original.py` | The original Fable5 server from the `tiiny-craft-runtime:v6` image |

Use fresh output directories. The compiler can reuse the work directory.

```sh
export TIINY_DISABLE_QUANTIZED_CACHE=1
python -m scripts.qwen4_decode.build_shortlist "$ROOT" "$WORK" "$OUTPUT/graphs"
python -m scripts.qwen4_decode.prepare "$ROOT/server-original.py" "$OUTPUT/graphs" "$OUTPUT/trial"
```

The builder checks the configuration hash and the weight index hash. It also checks that the new graph has the same inputs, caches and outputs as the installed decoder, plus `short_scores` and `short_ids`. `prepare.py` checks the server hash before it changes the server.

## Check on the device

Mount the trial directory at `/trial` and the original Fable5 model at `/model`. Mount both read-only in a separate `tiiny-craft-runtime:v6` test container. Inside the container, run:

```sh
cd /trial
sha256sum -c SHA256SUMS
MODEL_DIR=/model python time_model.py
```

`time_model.py` runs ten prompts. It changes which decoder runs first on each prompt. It compares token IDs and finish reasons with the original decoder, including greedy decoding, top-k 40 and a repetition penalty. It stops with an error on any difference.

For repeated timings, use:

```sh
MODEL_DIR=/model python benchmark.py --case chat followup long --temperature 0.7 0 --tokens 128 --repeats 5
```

The first run of each choice is a warmup. Summaries leave it out. Report speed as `(completion_tokens - 1) / decode_s`. `run_sync_s` is part of `run_sync_and_state_s`. Count it only once.

To check the sampler mapping where the native `tiiny_example` sampler is installed, run `python -m scripts.qwen4_decode.check_sampler`. It makes 10,240 seeded draws from synthetic FP16 scores, including ties.
