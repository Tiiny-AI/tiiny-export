# Qwen-Image

Run exported Qwen-Image (`qwen_image_2512`, `qwen_image_edit`) packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.image_gen.qwenimage21.demo --model-dir <package> \
    --prompt "A serene mountain lake at sunrise" --output output/image.png
```

Saves the generated image to `--output` and prints timing statistics. Pass `--image <ref.png>` (repeatable) for image-conditioned editing.

See `python -m tiiny_example.image_gen.qwenimage21.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install diffusers
```
