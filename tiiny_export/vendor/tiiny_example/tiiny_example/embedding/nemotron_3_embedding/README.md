# Nemotron 3 Embedding

Encode queries and documents with bidirectional mean pooling. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.embedding.nemotron_3_embedding.demo --model-dir <package> \
    --query "What is the capital of China?" --document "The capital of China is Beijing."
```

Repeat `--query` or `--document` for multiple texts. Prints vector shapes, norms and similarities.
Uses whole-sequence buckets (1024/2048/4096 tokens in current packages).

See `python -m tiiny_example.embedding.nemotron_3_embedding.demo --help` for all options.
