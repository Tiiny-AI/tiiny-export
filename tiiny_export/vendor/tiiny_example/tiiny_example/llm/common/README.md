# Text LLM

Run Qwen3, Llama, Ministral, MiniCPM5 or GLM47 Flash text packages. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.llm.common.demo --model-dir <package> \
    --prompt "Introduce yourself." --max-new-tokens 128
```

Prints the generated response to `stdout` (or writes it to `--output`) and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.common.demo --help` for all options.

## Extra Dependencies

Only required when running `ministral_3_*` models:

```bash
uv pip install mistral-common
```
