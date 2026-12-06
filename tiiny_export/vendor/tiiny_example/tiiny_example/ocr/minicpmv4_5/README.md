# MiniCPM-V 4.5

Run image understanding with an exported MiniCPM-V 4.5 package. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.ocr.minicpmv4_5.demo --model-dir <package> \
    --image-path <image.png> --prompt "Please describe the image." --max-new-tokens 128
```

Repeat `--image-path` for multiple images. Add `--enable-thinking` to enable thinking output.
The response streams to `stdout` (or saves to `--output`), while timing logs go to `stderr`. Still images only.

Known limitation: padded patches can affect vision features in current exported graphs;
the runtime mask alone cannot remove this influence.

See `python -m tiiny_example.ocr.minicpmv4_5.demo --help` for all options.
