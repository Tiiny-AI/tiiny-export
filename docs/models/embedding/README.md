# Embedding and Reranker

Select a family page for supported model types, stages, bucket capacities, runtime inputs and export commands.

| Family | Model types | Backends | Graph output |
|---|---|---|---|
| [Qwen3 Embedding](qwen3_embedding.md) | 0.6B, 4B, 8B | `craft` | Last valid token hidden state; runtime applies retrieval normalization |
| [Qwen3 Reranker](qwen3_reranker.md) | 0.6B, 4B, 8B | `craft` | Two logits, ordered `yes`, `no` |
| [Nemotron 3 Embedding](nemotron_3_embedding.md) | 1B, 8B | `craft` | Mean-pooled, L2-normalized vector |
| [Qwen3-VL Embedding](qwen3_vl_embedding.md) | 2B, 8B | `craft` | Last valid token hidden state from text/image input |
| [Qwen3-VL Reranker](qwen3_vl_reranker.md) | 2B, 8B | `craft` | Two logits from text/image input, ordered `yes`, `no` |

Runtime owns instructions, tokenization, embedding lookup and request preparation. The family pages identify
which pooling, normalization or scoring steps are included in each graph. The embedding exporters do not sample tokens.

For shared conventions, see the [CLI reference](../../reference/cli.md), [LLM ABI](../common/llm-abi.md) and
[RoPE conventions](../common/rope.md). Model defaults and version bounds come from `registry.py` and each family's `specs.py`.
