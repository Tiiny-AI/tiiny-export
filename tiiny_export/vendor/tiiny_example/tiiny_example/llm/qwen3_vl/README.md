# Qwen3-VL

Run dense or MoE Qwen3-VL packages with text or still images. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.llm.qwen3_vl.demo --model-dir <package> \
    --image-path <image.png> --prompt "Please describe the image." --max-new-tokens 128
```

Repeat `--image-path` for multiple images; omit it for text only. Output streams to `stdout`
(or writes to `--output`) and logs timing statistics to `stderr`. Use `--stop <text>` to add a
stop string. Packages with older per-bucket LLM paths need re-exporting.

See `python -m tiiny_example.llm.qwen3_vl.demo --help` for all options.
