# PP-OCRv6 Recognition

## Supported Model Types

| Model type | Default model | Version & backend support |
|---|---|---|
| `pp_ocrv6_medium_rec` | `PP-OCRv6_medium_rec` | no `transformers` version bound (requires PaddlePaddle checkpoint + `paddle`/`paddlex`); `craft` |

Defaults are declared in `specs.py`. Input uses height `48` across 10 width buckets (`320` to
`3200`) at batch size `1`.

## Submodules and Full Export Command

| Stage | Bucket/profile | Artifact kind | Runtime purpose |
|---|---|---|---|
| `text_recognition` | height `48` × width `320, 480, 640, 720, 960, 1280, 1600, 1920, 2560, 3200` (batch `1`) | Native Craft | PPLCNetV4 + SVTR recognizer; normalized line `pixel_values` in, per-position class probabilities (`probs`) out |

```bash
tiiny-export --model-type pp_ocrv6_medium_rec --model-dir /models/PP-OCRv6_medium_rec --output-name ppocrv6-runtime
```

## Model Module Partitioning

- **Runtime**: line resizing/padding to the smallest matching width bucket, FP32 normalization,
  CTC/argmax decoding over `probs` (`[1, sequence_length, head_out_channels]`, where
  `sequence_length = feature_height * feature_width`), and character-dictionary lookup.
- **Exported Graph** (`native Craft`): single-pass PPLCNetV4 backbone + SVTR neck/head
  ending in softmax probabilities (`pixel_values` → `probs`), with no attention mask, position input,
  or KV cache.
- **Copied Assets**: the tokenizer / character-dictionary directory (copied to the output package;
  `config.json` emits no tokenizer path key).

## Notes and Limitations

- Requires a PaddlePaddle checkpoint and importable `paddle` / `paddlex`; `--model-dir` defaults to
  the local directory `PP-OCRv6_medium_rec`.
- Weights default to 4-bit `ssfp` (`--int8` selects 8-bit) with FP32 LayerNorm;
  `--quant-groups` has no effect.
- Input is FP32 `pixel_values` `[1, 3, 48, width]` at batch size `1` and must match one of the ten
  declared `width_buckets` (`320, 480, 640, 720, 960, 1280, 1600, 1920, 2560, 3200`).
- Packaging requires all ten width buckets.
- See [Craft exporter guide](../../exporter/craft.md) and [CLI reference](../../reference/cli.md).

## License and Attribution

Tiiny Export's original exporter and Craft declarations are licensed under
[Apache-2.0](../../../LICENSE). `pp_ocrv6/` uses native Craft declarations
and loads checkpoint weights/configs at export time. See the
[OCR attribution inventory](../../../tiiny_export/exporters/ocr/THIRD_PARTY_NOTICES.txt) and
review upstream PP-OCRv6 checkpoint terms before redistributing generated packages.
