# Troubleshooting

Keep `output/<package>/logs/`, `artifacts.json`, the failing command, and the model type. Do not edit a manifest manually.

| Symptom | Check first | Recovery |
|---|---|---|
| Compiler environment check failed | `tiiny-export-env` wheel or Docker image version (`>= 0.2.0`), Python ABI match | `uv pip install -U "tiiny-export-env>=0.2.0"` or `docker pull tiinyinc/tiiny_export_env:cuda-latest` (`TIINY_EXPORT_SKIP_ENV_CHECK=1` bypasses for custom local HMCC builds) |
| Model load failure | model directory, tokenizer, `transformers` version | inspect registry and model-page limits |
| Craft compile failure | stage log under `latest/logs/`, diagnostic IR under `components/<stage>/ir/` | fix configuration/input and rerun the failed stage |
| Package has missing artifacts | `artifacts.json` manifest keys | complete missing stages, then run `package` |
| Qwen3-4B output flat or garbled at some steps, though the source checkpoint is confident ([#10](https://github.com/Tiiny-AI/tiiny-export/issues/10)) | 4-bit (default) FFN weight quantization error | re-export with `--quant-groups "attention=4,ffn=8"` or `--int8`, using a new `--output-name` |
| Numerical mismatch | bucket, dtype, mask, RoPE/cache | compare native PyTorch → Craft `Session` → compiled HMM |

For component-level failure isolation and numerical comparisons, read [Export Debugging](exporter/debugging.md). For state/layout issues, read [Attention State and Layout Checks](exporter/debugging.md#attention-state-and-layout); for tail kernels and weight-group failures, read [NPU Vector Alignment](exporter/optimization.md#npu-vector-alignment).

Validate LLM prefill and decode separately; validate VLM vision and LLM separately; image generation pipelines must also cover tile/profile boundaries.
