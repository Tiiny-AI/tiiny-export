# Unlimited OCR

Parse a document image or PDF and optionally save the results. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.ocr.unlimited_ocr.demo --model-dir <package> \
    --image-path <page.png> --output <output-dir> --stream
```

For PDFs, pass the PDF path to `--image-path` and install PyMuPDF (`pymupdf`).
Use `--max-new-tokens` to cap generated tokens or `--max-image-tokens` to reduce image tokens.

For multi-page inference in a single prefill:

```bash
python -m tiiny_example.ocr.unlimited_ocr.multi_image_demo --model-dir <package> \
    --image-path <page1.png> <page2.png> --output <output-dir> --max-new-tokens 2048
```

See `python -m tiiny_example.ocr.unlimited_ocr.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install tqdm
# Optional: PDF input support
uv pip install pymupdf
# Optional: legacy ONNX vision packages
uv pip install onnxruntime
```
