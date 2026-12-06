# FLUX.3 Klein HMM Runtime

This entrypoint runs the ABI-v4 split DiT pipeline with support for text-to-image generation, reference-image editing, and layout bounding-box annotations in prompts.

## Usage

Run from the `tiiny_example` directory with `--model-dir` pointing to an exported runtime package:

```bash
python -m tiiny_example.image_gen.flux3_klein \
  --model-dir /path/to/flux3_model \
  --resolution 1k --aspect-ratio 1:1 \
  --prompt-file prompt.txt --output-dir outputs/flux3
```

## Parameters and Resolutions

`--prompt` and `--prompt-file` are mutually exclusive; full scene descriptions are recommended. `--reference` may be passed multiple times (up to 10 images, 8,192 total reference tokens). Standard tiled VAE supports any 16-aligned reference dimensions; `--resize-references` rounds unaligned dimensions down to multiples of 16. Downscale images first if they exceed the reference token budget.

`--seed` defaults to `42`; `--steps` and `--alpha` default to the values in the model config (currently 16 steps and `alpha=6.93`). `--threads` defaults to `4` and `--log-level` defaults to `INFO`. `--initial-latents` accepts a `.npy` array of shape `[1, width * height / 256, 128]`.

| Aspect Ratio | 512 Preset | 1k Preset |
|---|---|---|
| 1:1 | 512x512 | 1024x1024 |
| 4:3 | 640x480 | 1280x960 |
| 3:4 | 480x640 | 960x1280 |
| 6:5 | 768x640 | — |
| 5:6 | 640x768 | — |
| 16:9 | 736x416 | 1536x864 |
| 9:16 | 416x736 | 864x1536 |
| 8:5 | — | 1536x960 |
| 5:8 | — | 960x1536 |

Outputs include `generated.png`, `final_latents.npy`, and `result.json`. Layout JSON can be appended to the end of the prompt using `[0, 1000]` coordinates ordered as `[y_min, x_min, y_max, x_max]`, referencing object IDs via `<id>` tags in the prompt text.

## Module Layout

| File | Responsibility |
|---|---|
| `demo.py`, `__main__.py` | CLI entrypoint, prompt loading, and output serialization |
| `model.py` | HMM and shared-weight loading, text encoding, reference encoding, and sampling |
| `denoiser.py` | Image/reference/text routing, packed concatenation, joint/output passes, and denoising loop |
| `preprocessing.py` | Tokenization, masks, RoPE, latent packing, and sampling schedules |
| `resolution.py` | Resolution presets and model capacity validation |
| `tailed_vae.py` | CPU-side tiling, padding, and overlap blending calling the HMM VAE via callback |

`tailed_vae.py` implements the runtime tiling logic for standard tiled VAE decoding without collecting or overriding GroupNorm statistics. Supported tile sizes are `256`/`320`/`512`/`768` with 25% default overlap: small images select the smallest tile that covers the image, while large images use the largest tile (edge alignment may increase effective overlap). Full-image ABI-v4 VAE packages with `vae.tiling=false` are still invoked at their fixed dimensions.

Configuration is read primarily from `config.json` (with fallback support for ABI-v4 `experiment.json` / `test_config.json`). Token embeddings use `.safetensors`. Legacy ABI-v3 full-image DiT, masked/shared-GN preview experiments, and old fixture verification scripts have been removed from this runtime directory.

Python API:

```python
from tiiny_example.image_gen.flux3_klein.model import Flux3KleinModel

model = Flux3KleinModel(model_dir)
image, latents = model.generate(prompt, width=1536, height=960, reference_images=[])
```
