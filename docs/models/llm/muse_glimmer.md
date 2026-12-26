# Muse Glimmer 1.5 30B

## Supported Model Types

| Model type | Default checkpoint | Requirements |
|---|---|---|
| `muse_glimmer_1_5_30b` | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Transformers 5.27.1 or later, BF16 safetensors, tokenizer and processor. One text request with up to one still image. |

The standard export includes the full target and image encoder. For speculative decoding, also download the matching [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) to a separate directory containing `config.json` and `model.safetensors`.

## Submodules and Full Export Command

Set `MODEL` and, optionally, `ASSISTANT` to the local checkpoint directories. Run from the repository root. A single compiler worker limits peak memory.

```bash
# Standard target, 65,536 tokens by default
tiiny-export --model-type muse_glimmer_1_5_30b --model-dir "$MODEL" \
  --output-name glimmer-64k --max-concurrent 1 export

# Include the optional assistant and verifier graphs
tiiny-export --model-type muse_glimmer_1_5_30b --model-dir "$MODEL" \
  --dflash2 "$ASSISTANT" --context-length 128K \
  --output-name glimmer-draft-128k --max-concurrent 1 export
```

`--context-length` accepts token counts or a `K` suffix (1,024 tokens). The default is `64K`. Choose a multiple of 64 from 2,304 through `256K` (262,144) at export time. For example, `98304` and `96K` select the same cache size. The minimum fits a 2,048-token local window and a 256-token prefill. Use a separate output name for each profile and repeat the same options for `stage` or `package`. Changing a packaged JSON value cannot resize a compiled graph.

| Stage | Kind | Buckets and outputs |
|---|---|---|
| `vision_encoder` | Craft | One 448×448 image, 1,024 patches and 256 projected image positions |
| `llm` | Craft | 256-row prefill and single-token decode sharing the 52-layer target weights |
| `llm` with `--dflash2` | Craft | Also exports feature prefill at 128, 192 and 256, short verification at 2, 3, 4, 6 and 8, rolling verification at 2, 4 and 8, per-width rank and repair, and a seven-row proposal head |
| `assistant` with `--dflash2` | Craft | Five layers, 176 history positions and a 16-position proposal block |

## Model Module Partitioning

The target uses rotary positions in the 39 sliding layers and no rotary positions in the 13 global layers. Global K/V caches use HMFP8. Sliding layers use FP16 caches. Text weights default to 4-bit SSFP and support `--int8` and `--quant-groups`. The image encoder uses 8-bit projections. The host handles tokenization, embedding lookup, image placement, attention masks, sampling and cache management.

DFlash-2 uses features from layers 1, 13, 25, 37 and 49. A 49,152-token shortlist favors English for proposals. The assistant uses 4-bit weights with 8-bit convolution kernel and selector projections. The runtime looks up predecessor and successor codebook rows and proposes up to seven tokens. The full target checks every proposal against all 202,048 tokens. On the first disagreement it emits the target choice and discards subsequent guesses.

The short verifier masks future **values** before the low-precision attention product. Once the local window fills, it processes attention rows in order. Global value updates also run in order. Before verification the runtime saves one or two affected 64-position packs. If a block is partially accepted, it restores the original packs and replays only consumed inputs. Within the final 192 positions the runtime returns the temporary pages to ordinary decoding so the full configured context remains usable.

## Notes and Limitations

- The [package checker](../../../scripts/muse_glimmer/check_export.py) reads the exported files without opening a device. Set `PACKAGE` to the output directory containing `config.json`.
- The [smoke test](../../../scripts/muse_glimmer/smoke.py) needs the [Tiiny runtime and example package](../../../tiiny_export/vendor/tiiny_example/README.md), Transformers and Pillow. Run the modules from the repository root. Use the same draft-enabled package and prompt for both text checks. The example defaults to single-token greedy decoding. Image requests always use that path and reject `--dflash2`.
- Larger context sizes increase memory use. The export limit does not guarantee that every precision and context combination will fit on a given device. Verify capacity, outputs and performance on XH2 before deployment. The CPU reference tests cover reduced floating-point models. Quantized results can differ.
- This exporter takes full checkpoints. It does not merge adapters or convert GGUF files. Video and multiple images per request are outside this profile.

```bash
python -m scripts.muse_glimmer.check_export "$PACKAGE"
# On an XH2 host
python -m scripts.muse_glimmer.smoke "$PACKAGE" --prompt "Why is the sky blue?"
python -m scripts.muse_glimmer.smoke "$PACKAGE" --prompt "Why is the sky blue?" --dflash2
python -m scripts.muse_glimmer.smoke "$PACKAGE" --prompt "Describe this photo." --image "$PHOTO"
```

See the [CLI](../../reference/cli.md), [LLM ABI](../common/llm-abi.md) and [RoPE conventions](../common/rope.md).

## Optional Extensions: Dynamic 4K W8 Vision & On-NPU `ArgMax`

### Dynamic 4K W8 Vision (`--vision-patch-capacity`)

Pass `--vision-patch-capacity 4096` (multiples of `256` from `1024` to `4096`) to opt into the dynamic multi-resolution W8 vision encoder (`craft/vision_dynamic.py`), which supports variable aspect ratios up to `4,096` patches (`1,024` projected image tokens). Leaving the flag unset preserves the default fixed `448×448` (`1,024`-patch) encoder.

### On-NPU `ArgMax` (`argmax_only=True`) & Fused DFlash-2 Module

`build_decoder(..., argmax_only=True)` and `build_verify(..., argmax_only=True)` return greedy token IDs (`"next_token"` / `"next_tokens"`) directly from the NPU instead of full `202,048`-vocab logits (`"logits"`), avoiding host logits transfer and CPU argmax when greedy decoding is used. Because `tanh(logits * factor) * cap` is strictly monotonic for positive `factor` and `cap`, the softcap is skipped in `argmax_only` mode without changing greedy tokens. The default (`argmax_only=False`) preserves full-logit outputs.

`craft/dflash2_fused.py` provides the standalone 5-layer fused DFlash-2 draft graph declarations and export pipeline (`export_dflash2_bundle`).
