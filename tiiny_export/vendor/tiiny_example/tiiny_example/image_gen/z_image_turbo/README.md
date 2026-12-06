# Z-Image-Turbo

Run exported Z-Image (`z_image_turbo`, `z_image`) packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.image_gen.z_image_turbo.demo --model-dir <package> \
    --prompt "A serene mountain lake at sunrise" --output output/image.png
```

Saves the generated image to `--output` and prints timing statistics.

See `python -m tiiny_example.image_gen.z_image_turbo.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install diffusers
```
