# Qwen3 Reranker

Score and rank documents against a query. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.embedding.qwen3_reranker.demo --model-dir <package> \
    --query "What is the capital of China?" --document "The capital of China is Beijing."
```

Repeat `--document` for multiple candidates. Prints relevance scores and ranking.

See `python -m tiiny_example.embedding.qwen3_reranker.demo --help` for all options.
