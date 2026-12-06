# Unlimited-SVG

Run exported Unlimited-SVG (`unlimited_svg`) image-to-SVG Craft packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.ocr.unlimited_svg.demo --model-dir <package> \
    --image-path <image.png> --output output/result.svg
```

Extracts the generated `<svg>...</svg>` block (or prints raw decoded text with `--raw`) to `stdout` or `--output`, and logs timing statistics to `stderr`.

See `python -m tiiny_example.ocr.unlimited_svg.demo --help` for all options.
