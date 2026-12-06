# RoPE in Exported Graphs

Text graphs usually bake rotary tables at export time, then slice or gather them for each step. Vision graphs may
compute or slice fixed-grid tables inside the graph. This page describes the shared rules and layouts; model pages give
table lengths, partial-rotary dimensions, and family-specific exceptions.

## 1. Shared rules

- The rope type must be static; a checkpoint configured with a `dynamic` rope type fails export instead of producing an
  invalid static table.
- Inverse frequencies (`inv_freq`) are rebuilt in float32 from checkpoint rotary parameters rather than promoted from a
  checkpoint's FP16/BF16 buffer, avoiding precision loss in precomputed `cos`/`sin` tables.
- `attention_scaling` — the factor returned by YaRN / linear / NTK-scaling initializers — is folded into the precomputed
  `cos`/`sin` tables, so scaled rotary variants need no extra runtime ops.
- Rotary ops receive 4-D `(batch, 1, seq, rotary_dim)` `cos`/`sin` tensors in layouts A–C: layout A slices the
  precomputed `[1, 1, S, D]` table directly, layout B gathers per-axis entries and combines them with static masks, and
  vision paths broadcast per-axis row/column tables.
- Text table lengths follow the configured cache capacity or checkpoint position bound; vision tables follow the bucket
  or dynamic grid dimensions.

## 2. Table length

Each family builds rotary tables for the bound required by its native Craft graph:

| Rule | Families |
|---|---|
| configured cache capacity / `max_sequence_length` | qwen3, llama, qwen3_moe, ministral3, gpt_oss, qwen3_5, qwen3_5_moe, qwen3_vl, qwen3_moe_vl, firered_ocr, minicpmv4_5, unlimited_ocr |
| vision grid bound (`max_grid_hw` or dynamic ViT grid) | vision towers (per-axis tables) |

## 3. Layout A — precomputed table plus a dynamic slice window

The most common shape: bake `[1, 1, max_seq_len, head_dim]` once, then slice an `input_sequence_length`-wide
(bucket-capacity) window starting at `past_seq_length` per call.

- Families: qwen3, llama, qwen3_moe, ministral3, gpt_oss, qwen3_5_moe, minicpmv4_5, unlimited_ocr.
- Only the slice start (`past_seq_length`) is dynamic; the slice width is the compiled bucket constant.
- Positions therefore come from `past_seq_length` alone: there is no separate position id input, and every row in a call
  is contiguous from `past_seq_length`.

## 4. Layout B — one table plus a per-token M-RoPE gather

M-RoPE families keep a single un-interleaved table and build the three-axis pair per token from explicit id tensors,
because height/width ids cannot be derived from `past_seq_length`.

- Families: qwen3_5, qwen3_vl, qwen3_moe_vl, firered_ocr.
- Each gather indexes the table with `time_position_ids`, `height_position_ids`, and `width_position_ids`, applies the
  interleaved M-RoPE section masks, and sums them.
- The id tensors are graph inputs that must stay inside the table (`0 … table_length - 1`). Text-only requests repeat
  one position on all three axes.

## 5. Layout C — vision towers

Vision towers in VLM families use per-axis tables plus per-token row/column ids (`rotary_pos_ids`, int64 `[N, 2]`): the
token's row and column entries are concatenated, doubled to `head_dim`, and broadcast to `(1, 1, N, head_dim)`.

## 6. Partial rotary

Some checkpoints rotate only part of each head: qwen3_5, qwen3_5_moe, and unlimited_ocr.
The rotary width comes from `partial_rotary_factor` or dedicated head dimensions in the checkpoint. Graphs separate
rotary and pass-through channels, apply RoPE to the rotary part, then concatenate them back. Qwen3.5 rotates a prefix.
Families whose checkpoint stores rotary pairs interleaved re-lay the Q/K projection weights at export time so pairs are
contiguous (for example, `unlimited_ocr`); that is a weight-layout transform, not a value change.

## 7. What a family page states

A family page should name:

1. the table length rule (section 2) and where it comes from;
2. the layout (A, B, or C);
3. whether `mrope_section` comes from `rope_parameters` / `rope_scaling`;
4. partial-rotary dimensions (if any) and any weight re-layout for interleaved pairs;
5. whether positions are graph inputs (`time/height/width_position_ids`, `rotary_pos_ids`) or derived from `past_seq_length`;
6. any sibling-specific deviation, such as `qwen3_5_moe`'s shared position stream.

## 8. Page map

| Page | Layout | Table length | Notes |
|---|---|---|---|
| [Qwen3 Text LLM](../llm/qwen3.md) | A | configured cache capacity | full-head rotary |
| [Llama and MiniCPM5 Text LLM](../llm/llama.md) | A | configured cache capacity | — |
| [Qwen3 MoE Text LLM](../llm/qwen3_moe.md) | A | configured cache capacity | full-head rotary |
| [Qwen3.5](../llm/qwen3_5.md) | B (interleaved masks) | configured cache capacity | partial rotary |
| [Qwen3.5 / Qwen3.6 MoE](../llm/qwen3_5_moe.md) | A + static T/H/W masks | configured cache capacity | partial rotary, shared position stream |
| [Ministral 3 Text LLM](../llm/ministral3.md) | A | configured cache capacity | full-head rotary |
| [GPT-OSS Text LLM](../llm/gpt_oss.md) | A | configured cache capacity | YaRN scaling precomputed through `attention_scaling` |
| [Qwen3-VL](../llm/qwen3-vl.md) | B (text) + C (vision) | configured cache capacity; vision grid | dynamic ViT |
| [Qwen3 MoE-VL](../llm/qwen3_moe_vl.md) | B (text) + C (vision) | configured cache capacity; vision grid | dynamic ViT |
| [FireRed-OCR](../ocr/firered_ocr.md) | B (text) + C (vision) | configured cache capacity | vision per-axis rotary |
| [MiniCPM-V 4.5](../llm/minicpmv4_5.md) | A | configured cache capacity | text-side only |
| [Unlimited-OCR](../ocr/unlimited_ocr.md) | A | configured cache capacity | partial rotary + Q/K weight re-layout |
| [PP-OCRv6 Recognition](../ocr/pp_ocrv6.md) | — | — | no rotary: convolutional recognizer |
