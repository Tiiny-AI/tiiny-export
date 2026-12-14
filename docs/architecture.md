# Architecture

```text
Model directory → Craft build-group compilation → CraftBundle (HMM + ports + weights)
                → CPU ONNX export / runtime assets (where declared)
                → asset copy → config.json + artifacts.json → runtime package
```

`ComponentSpec` declares each component as `craft`, `cpu_onnx`, or `runtime`. Craft components materialize all declared buckets as one SDK bundle (`CraftBundle`), CPU ONNX components are exported and copied for CPU-side execution (e.g. `unlimited_ocr` SAM/CLIP, `sensenova` image embedder/pixel head), and runtime components copy assets. Buckets identify export profiles, commonly static shapes such as LLM prefill `[256]`/decode `[1]` or dynamic-capacity profiles.

| Layer | Responsibility | Must not contain |
|---|---|---|
| `specs.py` | model topology, buckets, capacities, and runtime assets (`MODELS`) | `tiiny_ir` / `tiiny_craft` imports |
| `exporter.py` | stage orchestration, packaging, config building | weight loading, dummy inputs, graph rewrites |
| `craft/` (`specs.py`, `export.py`, `weights.py`) | Craft build groups, native graphs, and weight resolvers | dynamic request branching |
| `config_builder.py` | runtime settings and paths from `specs.py` and recorded artifacts | `.craft.*` imports or inferred component filenames |
| runtime | tokenization, sampling, masks, cache bookkeeping and tiling | export/compile orchestration |

Dependencies flow unidirectionally from `specs.py` to `craft/specs.py`, `config_builder.py`, `exporter.py`, and `craft/export.py`; `config_builder.py` never imports from `.craft.*`.

`native/` holds source-equivalent PyTorch modeling code; `craft/` defines native `tiiny_craft` graphs, build groups, and weight resolvers. Every stage updates `artifacts.json` with active HMM paths, weight packages, and Craft metadata. `package` rebuilds only from a complete manifest.

Each `<model_name>/` places Craft declarations under `craft/` (`specs.py`, `export.py`, and model-specific graph builders), while `exporter.py`, `specs.py` (`MODELS`), `config_builder.py`, and shared `native/` modules stay at `<model_name>/`. SDK-free Craft spec helpers such as `exporters/common/craft_vision_specs.py` remain outside `exporters/common/craft/` so spec discovery does not eagerly import `tiiny_ir`.

Craft uses native HMM and shared-weight records with no fabricated ONNX path.
Every native component belongs to a `CraftBuildGroup`; a single component is a
one-member group. The backend returns one `CraftBundle` containing a root directory,
logical component records and a shared weight-package table. Each bucket pairs its
HMM and ports, and each component explicitly references a weight package. The
publisher validates the entire group, replaces its declared deployment files in
place, and commits all registry entries together. A failed installation or manifest
commit restores the prior files. Output directories are isolated by the user.

The main pipeline owns runtime assets/config and the authoritative `artifacts.json`.
Package-only validates materialized artifacts without compiler imports or weight
materialization. Standalone LLM/image helpers only inspect or compile graphs; H3 additionally exposes
raw DiT Bundle materialization for diagnostics. Runtime assembly stays in the pipeline.
Common infrastructure lives in `exporters/common/craft/` (`build.py`, `dynamic.py`, `graph.py`, `pipeline.py` with `GraphEntry` and `CraftExportPipeline`, `schedule.py`, `weights.py`, `windowing.py`, `artifacts.py`, `inspect.py`, `scheduler.py`); JSON I/O, quantization option parsing, diagnostics and Python process execution live in `core`. Groups run in stage order; bucket workers
run concurrently within a group via `CraftExportPipeline` and `CraftAsyncScheduler`
using the CLI `--max-concurrent` resource budget. One run context captures stages/workers under
`<work-dir>/<output-name>/runs/<run-id>/`; `<work-dir>/<output-name>/latest` points
to the latest run. Native diagnostic IR lives in `components/<stage>/ir/<graph-name>/`
within that run. Cache data lives in `<work-dir>/<output-name>/_shared_cache/craft/` (and
`TIINY_CRAFT_CACHE_DIR` when overridden) under `sdk/`, `compile_samples/<group>/`, and `scheduling/`.
The output package contains deployment files and `artifacts.json`, with no new
UUID generations, build logs, compiler requests or diagnostic IR.

Full Craft reruns load completed stages and reuse them when declared files,
checkpoint configuration and payload file size/mtime, implementation and tool
fingerprints still match. Explicit stage selection rebuilds that stage unless
`--reuse-artifacts` is supplied. Each successful stage persists the manifest, so
a later failure does not discard earlier work. Package-only validates the
complete manifest without recompilation. SDK cache failures retain their working
directories and never receive a successful cache marker.

## Unified Packaging and Dynamic Craft ViT

Craft packages standardize external weight packaging:

```text
<package>/
├── config.json              # weight_manifests: {component: "<component>/weights.bin.json"}
├── <component>/
│   ├── weights.bin
│   ├── weights.bin.json
│   └── <stem>.hmm           # plus <stem>.ports.json
```

In `tiiny_example`, host-side session inputs and outputs use `torch.Tensor` and port types use `torch.dtype`. `HmSession` handles conversion to the SDK's contiguous CPU arrays and wraps each fresh output download as a tensor. KV and recurrent buffers stay on the device. Fixed image graphs use the same session through `image_gen.common.graph.load_graph_session`.

The standalone open-source C++20 direct NPU runtime (`tiiny_export/vendor/tiiny_runtime/` → `tiiny-runtime-base` / `tiiny_runtime`, distributable as prebuilt `aarch64` wheels with zero external SDK or `LD_LIBRARY_PATH`) handles device execution and weight loading. Pure-Python `tiiny_example` (`common/runtime/`, `common/dynamic_vision.py`, `architectures/`) loads external manifests via `tiiny_runtime.WeightPackage`, binds logical ports through `PortMap` / `CraftSession` (using on-device fast zero-fill for `sdk_scratch` and KV/state caches), and executes single-bucket dynamic Craft ViT encoders declared by `dynamic_vision` / `vision.dynamic` and `vision_ports_path` across multimodal LLM and embedding models.
