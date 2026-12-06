# GPT-OSS

Run GPT-OSS text generation with sliding-window attention. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.llm.sliding_window.demo --model-dir <package> \
    --prompt "Introduce yourself." --max-new-tokens 128
```

Prints the generated response to `stdout` (or writes it to `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.sliding_window.demo --help` for all options.
