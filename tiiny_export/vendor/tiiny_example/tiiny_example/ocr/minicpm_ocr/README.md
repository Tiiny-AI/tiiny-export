# MiniCPM-OCR

Run exported MiniCPM-OCR (`minicpm_ocr`) document recognition packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.ocr.minicpm_ocr.demo --model-dir <package> \
    --image-path <image.png> --max-new-tokens 128
```

Prints the recognized text to `stdout` (or saves it with `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.ocr.minicpm_ocr.demo --help` for all options.
