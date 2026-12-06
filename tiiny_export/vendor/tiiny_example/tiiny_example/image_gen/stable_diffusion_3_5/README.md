# Stable Diffusion 3.5

Run exported Stable Diffusion 3.5 (`sd3.5_*`) packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.image_gen.stable_diffusion_3_5.demo --model-dir <package> \
    --prompt "A serene mountain lake at sunrise" --output output/image.png
```

Saves the generated image to `--output` and prints timing statistics.

See `python -m tiiny_example.image_gen.stable_diffusion_3_5.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install diffusers
```
