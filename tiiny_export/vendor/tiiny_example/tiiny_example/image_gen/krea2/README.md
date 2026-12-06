# Krea 2

Run exported Krea 2 image generation packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.image_gen.krea2.demo --model-dir <package> \
    --prompt "A serene mountain lake at sunrise" --output output/image.png
```

Saves the generated image to `--output` and prints timing statistics.

See `python -m tiiny_example.image_gen.krea2.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install diffusers
```
