# Gemma4 E2B / E4B

Run text generation or describe a single image. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.llm.gemma4_e.demo --model-dir <package> \
    --prompt "Introduce yourself." --max-new-tokens 128

python -m tiiny_example.llm.gemma4_e.demo --model-dir <package> \
    --image-path <image.png> --prompt "Please describe the image."
```

Image inference requires a vision-enabled package. Prompt and image must fit its exported
vision prefill capacity (256 tokens in current packages). Prints the response to `stdout`
(or writes it to `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.gemma4_e.demo --help` for all options.
