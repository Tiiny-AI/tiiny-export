# CLI Reference

`tiiny-export` accepts shared options before its subcommand; omitting a subcommand runs `export`. Run `tiiny-export --help` for the authoritative option list and supported `--model-type` choices from [registry.py](../../tiiny_export/exporters/registry.py).

## Subcommands

| Command | Purpose |
|---|---|
| `export` | Export selected/all stages and package a runtime model (default when omitted) |
| `stage <names>` | Run comma-separated stages and update `artifacts.json` |
| `package` | Assemble a runtime package from a complete existing manifest |
| `list-stages` | Print declared stages for `--model-type` |

## Common Options

- **Core paths & selection**: `--model-type`, `--model-dir`, `--project-root`, `--work-dir`, `--output-dir`, `--output-name`.
- **Concurrency & precision**: `--max-concurrent`, `--int8`, `--quant-groups`. `--max-concurrent` bounds parallel graph compilations (`0` unlimited), while Craft SDK `jobs` controls internal block parallelism.
- **Multi-checkpoint paths**: `--tokenizer-dir`, `--extra-path`, `--codec-dir`, `--vae-dir`, `--preprocess-dir`, `--whisper-model-dir`.
- **Stage & artifact control**: `--stages`, `--skip-stages`, `--reuse-artifacts`, `--skip-postprocess`, `--ui auto|rich|plain`.

## Workspaces and Artifacts

Export and compile logs live under `<work-dir>/<output-name>/latest/` (a symlink to `runs/<run-id>/`), with stage log aliases in `logs/` and the full trace in `run.log`.

- **Native Craft bundles** compile through `tiiny_craft` / `tiiny_ir` and publish HMMs, generated `.ports.json` metadata, and unified `<component>/{weights.bin,weights.bin.json}` manifests. Native Craft bundles overwrite their declared output paths; use `--output-name` or a separate `--output-dir` for isolation.
- **CPU ONNX components** (used by `unlimited_ocr` and `sensenova`) export directly via `torch.onnx.export` and are copied into the output directory alongside their external data files.
- **Incremental `stage` & `package`**: Full reruns reuse valid completed Craft stages; explicit `stage` selection rebuilds named stages unless `--reuse-artifacts` is set. A failed later stage retains earlier successes in `artifacts.json`. `package` requires a complete manifest, never invokes compilation or requantization, and checks recorded build inputs and asset files.

See the [Model Catalog](../models/README.md) for per-model stages and buckets, and [Native Craft Backend](../exporter/craft.md) for shared Craft mechanics.
