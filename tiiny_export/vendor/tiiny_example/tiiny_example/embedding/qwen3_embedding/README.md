# Qwen3 Embedding

Encode queries and documents and compare their similarity. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.embedding.qwen3_embedding.demo --model-dir <package> \
    --query "What is the capital of China?" --document "The capital of China is Beijing."
```

Repeat `--query` or `--document` for multiple texts. Add `--no-normalize` to disable normalization.
Prints vector shapes, norms and similarities.

See `python -m tiiny_example.embedding.qwen3_embedding.demo --help` for all options.
