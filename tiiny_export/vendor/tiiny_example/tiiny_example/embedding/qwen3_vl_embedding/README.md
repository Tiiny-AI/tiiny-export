# Qwen3-VL Embedding

Compare a text query with a text or image document. Complete the [installation](../../../README.md#install) first,
then run from the repository root with an exported runtime package.

```bash
python -m tiiny_example.embedding.qwen3_vl_embedding.demo --model-dir <package> \
    --query "A page about GLM-OCR" --image-path <page.png>
```

For text documents, use `--document "..."`; it can also accompany images.
Repeat `--image-path` for multiple still images. Prints vector shapes, document norm and similarity.

See `python -m tiiny_example.embedding.qwen3_vl_embedding.demo --help` for all options.
