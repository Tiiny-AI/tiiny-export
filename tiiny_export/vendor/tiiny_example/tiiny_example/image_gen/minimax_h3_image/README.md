# MiniMax-H3-Image HMM Runtime

Runs MiniMax-H3-Image text-to-image generation on HMM devices using 6-step DiT/PDD denoising and 256-pixel tiled VAE decoding.

## Usage

Run from the `tiiny_example` directory with `--model-dir` pointing to a runtime package containing `config.json`, compiled HMM graphs, and text encoder assets:

```bash
python -m tiiny_example.image_gen.minimax_h3_image \
  --model-dir /path/to/runtime_package \
  --prompt 'A small red fox sitting on a moss-covered rock in a sunlit forest.' \
  --resolution 1k --aspect-ratio 1:1 --seed 42 \
  --output-dir output_minimax_h3_image/fox
```

Pass `--check` to validate the selected resolution configuration and required files before loading the model. Use `--list-resolutions` to inspect presets, or `--prompt-file` to read the prompt from a file (up to 256 prompt tokens).

Outputs include `generated.png`, normalized `final_latents.npy`, and `result.json` with generation parameters and timings. From Python, import `MiniMaxH3ImageModel` from `tiiny_example.image_gen.minimax_h3_image.model`.

## Resolutions

Defaults to `1k`, `1:1`. Dimensions are listed as `width x height` and must be available in the exported runtime package.

| Aspect Ratio | 720 | 1k | 1.5k |
|---|---|---|---|
| 1:1 | 736x736 | 1024x1024 | 1536x1536 |
| 4:3 | 832x640 | 1184x896 | 1792x1344 |
| 3:4 | 640x832 | 896x1184 | 1344x1792 |
| 16:9 | 960x544 | 1376x768 | 2048x1152 |
| 9:16 | 544x960 | 768x1376 | 1152x2048 |

## Preparing a Runtime Package

```bash
python -m tiiny_example.image_gen.minimax_h3_image.prepare_package \
  --build-dir /path/to/minimax_compile_batch \
  --output-dir /path/to/runtime_package \
  --weights-dir /path/to/MiniMax-H3-Image \
  --text-encoder-dir /path/to/MiniMax-H3-Image/text_encoder
```

This script generates a schema-1 `config.json` and collects compiled HMM artifacts, tokenizer assets, token embeddings, and text encoder configuration. Pass `--allow-incomplete` if compilation is still in progress to package available artifacts and record missing ones, then re-run once compilation finishes.

## Reproducible Inference

- `--initial-latents` accepts a normalized NumPy array of shape `[1, 24, H/16, W/16]`.
- Pass both `--cached-text-features` and `--valid-text-tokens` to skip the text encoder. Cached features expect `hidden_states[50]` before the final norm for the same prompt, with shape `[1, T, 5120]`.
