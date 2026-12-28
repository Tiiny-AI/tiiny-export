# Qwen3.5 / Qwen3.6

Run dense or MoE packages with text and optional image inputs. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.llm.qwen3_5.demo --model-dir <package> \
    --prompt "Introduce yourself." --max-new-tokens 128

python -m tiiny_example.llm.qwen3_5.demo --model-dir <package> \
    --image-path <image.png> --prompt "Please describe the image."

# Force baseline single-token decode on an MTP-enabled package (e.g. qwen3_5_9b_mtp)
python -m tiiny_example.llm.qwen3_5.demo --model-dir <mtp-package> \
    --prompt "Introduce yourself." --max-new-tokens 128 --no-mtp
```

Repeat `--image-path` for multiple images. Image inference needs a package with vision graphs;
MoE language graphs must expose three-axis position inputs. Packages exported with `qwen3_5_9b_mtp`
automatically enable Multi-Token Prediction (MTP) speculative decoding (logging `acceptance_rate`
and `avg_accepted_per_round` alongside decode throughput); pass `--no-mtp` to run standard
single-token decode for comparison. Prints the response to `stdout` (or writes it to `--output`)
and logs timing statistics to `stderr`.

See `python -m tiiny_example.llm.qwen3_5.demo --help` for all options.
