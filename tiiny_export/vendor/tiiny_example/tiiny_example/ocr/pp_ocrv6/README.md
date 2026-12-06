# PP-OCRv6 recognition

Recognize text in an already cropped text image. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.ocr.pp_ocrv6.demo --model-dir <package> --image-path <crop.png>
```

Prints recognized text and confidence as JSON to `stdout` (or writes it with `--output`) and logs timing to `stderr`. Text detection is a separate model.

See `python -m tiiny_example.ocr.pp_ocrv6.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install opencv-python-headless
```
