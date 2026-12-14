# Shared LLM Graph ABI

This page covers the text graphs in the LLM, VLM and autoregressive OCR exporters. Model pages specify extra
position, mask, vision and state tensors. PP-OCRv6 is a recognizer and does not use this ABI.

Use the [logical input names for each text graph](../../../tiiny_export/vendor/tiiny_example/docs/architecture.md#text-graph-inputs).
The length names below describe their meaning. Each model calls the ports declared by its exporter.

## Lengths and padding

`input_sequence_length` is the static input capacity of a bucket, commonly 256 for prefill or 1 for decode.
`current_input_length` is the number of valid new tokens; `past_seq_length` is the number already cached. Both
length inputs are int32 tensors of shape `[1]` for the batch-1 exports.

- Keep embeddings and other sequence inputs at the compiled bucket shape, including a partially filled final chunk.
- Place valid tokens first and pad the remaining slots. Use `1 <= current_input_length <= input_sequence_length` and
  advance `past_seq_length` by the valid length, not by the bucket capacity.
- KV writes use the valid length; last-token gather uses `current_input_length - 1`. A static gather output shape
  does not make its index static. Decode uses capacity and valid length 1.
- A RoPE slice window has the bucket's width and starts at `past_seq_length`. Its bounds must fit the precomputed
  table even when some input slots are padding. The valid KV range must also fit the configured cache capacity.
- Runtime-built masks, M-RoPE ids and deepstack features must follow the same padding layout. Hybrid Qwen3.5 graphs
  additionally need `linear_mask` and conv/recurrent state feedback; check padded state updates separately.

Verify partial prefill, chunk boundaries, and decode against native execution for the target Craft HMM and runtime.
Model-specific restrictions still apply. Cache writes are limited by the length input; the tensor capacity remains static.

## Exported input names

Native Craft build groups publish their exact tensor port names in each component's `ports.json` manifest (such as
`inputs_embeds`, `past_seq_length`, `current_input_length`, and per-layer KV cache ports). Packaging records the
resulting HMM graphs, `ports.json`, and unified weight manifests in `config.json`.
