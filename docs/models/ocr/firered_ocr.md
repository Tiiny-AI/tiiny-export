# FireRed-OCR

## Supported Model Types

| Model type | Default model | Version & backend support |
|---|---|---|
| `firered_ocr` | `FireRedTeam/FireRed-OCR` | `transformers >= 4.57.6`; `craft` |

Defaults are declared in `specs.py`. Context length is `16384` (28 LLM layers); vision uses `768:768`
(24 layers).

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `vision_encoder` | image `768:768` | Native Craft | image patch features (`pooler_output`) and three DeepStack tensors |
| `llm` | prefill `[256]`, decode `[1]` | Native Craft | autoregressive text decoding; token embeddings, M-RoPE ids, DeepStack, and KV state in, logits out |

```bash
tiiny-export --model-type firered_ocr --model-dir /models/FireRed-OCR --output-name firered-ocr-runtime
```

## Model Module Partitioning

- **Runtime**: image preprocessing, prompt/image-token assembly, vision position indices/weights
  (`pos_indices`, `pos_weights`, `rotary_pos_ids`) and masks (`attention_mask`, `valid_patch_mask`),
  token embedding lookup, three int32 M-RoPE position-id tensors (`time_position_ids`,
  `height_position_ids`, `width_position_ids`), sampling, and KV cache bookkeeping.
- **Exported Graph** (`native Craft`): 24-layer vision encoder (`hidden_states` and
  position/mask inputs → `pooler_output` + `deepstack_features_{0,1,2}`) and 28-layer autoregressive
  text decoder/LM head (`inputs_embeds`, M-RoPE ids, `past_seq_length`, `current_input_length`,
  `deepstack_image_embeds_{0,1,2}`, and 28 K/V cache pairs → last-position `logits`). DeepStack
  features are injected after decoder layers 0, 1, and 2; pass zero tensors for text-only requests.
- **Copied Assets**: `token_embedding.safetensors` and the tokenizer directory.

## Notes and Limitations

- Text weights default to 4-bit `ssfp`; `--int8` selects 8-bit. `--quant-groups` supports `attention`
  and `mlp`. Passing `--int8` also enables 8-bit `vision_encoder` weights.
- The `768:768` vision profile has a static `2304`-patch (`576` image-token) grid; `config.json`
  publishes `max_patch_tokens`, `max_image_tokens`, `max_grid_hw`, and `num_grid_per_side` along
  with per-profile `hmm_vision_path`, `hmm_prefill_path`, and `hmm_decode_path` under `models`.
  The Qwen3-VL runtime loads the shared text graphs from top-level `prefill_path` and `decode_path`
  with their matching `prefill_ports_path` and `decode_ports_path` descriptors.
- KV caches and M-RoPE tables cover `16384` positions at batch size `1`. Only the gathered last
  position is projected; trim padding with `current_input_length` when validating.
- Packaging requires every declared stage and profile.
- See [Craft exporter guide](../../exporter/craft.md), [CLI reference](../../reference/cli.md),
  [shared LLM ABI](../common/llm-abi.md), and [RoPE conventions](../common/rope.md) (Layout B for
  text M-RoPE, Layout C for vision RoPE).

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under
[Apache-2.0](../../../LICENSE). `firered_ocr/` implements Qwen3-VL architecture computation in native Craft, attributed in the
[LLM attribution inventory](../../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt). See the
[OCR attribution inventory](../../../tiiny_export/exporters/ocr/THIRD_PARTY_NOTICES.txt); checkpoint
distribution terms remain separate.
