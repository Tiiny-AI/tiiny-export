# MOSS Image HMM runtime

Requires schema 3 `joint_tokens` packages with self-contained HMM graphs
and a tiled VAE.

## Run

From the TiinyExample repository root, set `--model-dir` to your model package:

```bash
export PYTHONPATH="$PWD/tiiny_example/runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/tiiny_example/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

.venv/bin/python -m tiiny_example.image_gen.moss_image \
  --model-dir /path/to/MOSS-Image-SFT-JointTokens-INT8 \
  --prompt "A refrigerator beside a kitchen counter with a fruit bowl." \
  --resolution 512 --aspect-ratio 16:9
```

Outputs `generated.png` and `result.json` with settings and component timings.

## Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model-dir` | Required | Model package directory |
| `--prompt` / `--prompt-file` | Exactly one required | Text or UTF-8 prompt file |
| `--negative-prompt` | Empty | Negative prompt |
| `--seed` | 42 | Random seed |
| `--steps` | Package setting (50) | Euler denoising steps |
| `--resolution` | `1k` | `512` or `1k` tier |
| `--aspect-ratio` | `1:1` | Ratio from the table below |
| `--guidance-scale` | Package setting (3) | CFG scale; 1 runs positive prediction only |
| `--vae-tile-size` | Automatic | Tile edge: 256, 320, 512 or 768 pixels |
| `--initial-latents` | None | FP32 `.npy` of shape `[1,128,H/16,W/16]` |
| `--threads` | 4 | CPU Torch threads |
| `--output-dir` | `output_moss_image/generation` | Output directory |
| `--log-level` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## Output sizes

Dimensions are width × height in pixels; the selected size must be packaged.

| Ratio | 512 tier | 1K tier |
| --- | --- | --- |
| 1:1 | 512×512 | 1024×1024 |
| 3:4 | 480×640 | 960×1280 |
| 4:3 | 640×480 | 1280×960 |
| 6:5 | 768×640 | — |
| 5:6 | 640×768 | — |
| 16:9 | 736×416 | 1536×864 |
| 9:16 | 416×736 | 864×1536 |
| 8:5 | — | 1536×960 |
| 5:8 | — | 960×1536 |

## Notes

- Text supports up to 4096 tokens including the chat template, using
  256-token prefill chunks with caches reset for each prompt.
- The default negative branch skips main DiT block 22.
- VAE selects the largest tile fitting the shorter image edge, with 25%
  overlap. The final window may overlap more; oversized tiles are padded
  and cropped. Independent tile GroupNorm statistics can produce differences
  from full-frame decoding.
