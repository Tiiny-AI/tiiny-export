# FireRed-OCR

Convert a document image to Markdown using the default OCR prompt. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.ocr.firered_ocr.demo --model-dir <package> \
    --image-path <page.png> --max-new-tokens 2048
```

Processes one image. Use `--prompt` to change the instruction, `--max-new-tokens` to limit output, and `--output` to write to a file.

See `python -m tiiny_example.ocr.firered_ocr.demo --help` for all options.
