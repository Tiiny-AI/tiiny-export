# MiniCPM-V 4.6

Run exported MiniCPM-V 4.6 text and vision-language packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.llm.minicpmv4_6.demo --model-dir <package> \
    --prompt "Introduce yourself concisely." --max-new-tokens 128
```

Prints the generated response to `stdout` (or writes it to `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.minicpmv4_6.demo --help` for all options.
