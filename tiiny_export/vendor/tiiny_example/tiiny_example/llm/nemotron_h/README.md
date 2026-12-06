# Nemotron-H

Run exported Nemotron-H (`nemotron3_nano_4b`) hybrid Mamba2 + Attention packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.llm.nemotron_h.demo --model-dir <package> \
    --prompt "Introduce yourself concisely." --max-new-tokens 128
```

Prints the generated response to `stdout` (or writes it to `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.nemotron_h.demo --help` for all options.
