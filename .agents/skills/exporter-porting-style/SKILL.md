---
name: exporter-porting-style
description: Enforce tiiny_export porting style for Craft model exporters. Covers per-model directory isolation (R1), thin orchestration and Craft module layout (R2), Craft-only NPU path (R3), compute-in-graph vs safetensors asset boundaries (R4), minimal runtime config.json (R5), and fixed default quantization policy (R6). Use when writing, porting, reviewing, or refactoring an exporter under tiiny_export/exporters/<family>/<model>/.
---

# Exporter Porting Style

An exporter is a per-model port of one upstream architecture, not a cross-model framework.
Duplication between models is cheap; a leaky abstraction shared across unrelated models is expensive.

| Contract | Rules | Failure it prevents |
| --- | --- | --- |
| Isolation & layout: one directory, thin orchestration, flat `craft/` | R1–R2 | a port that cannot be deleted or reviewed alone |
| NPU path: native Craft only | R3 | reintroducing HMONNX/HMCC/xhquant dependencies |
| Graph vs asset boundary: compute in Craft, static tables in `.safetensors` | R4 | runtime reimplementing model layers |
| Runtime contract: minimal `config.json` matching `tiiny_example` | R5 | config drift between exporter and runtime |
| Quantization: fixed defaults, not silent tuning | R6 | accuracy regressions hidden in refactors |

**Litmus test**:
1. If this model directory were deleted, would any other model break?
2. Does each file under `craft/` map cleanly to one role (`model`, `graph`, `weights`, `export`, `specs`)?
3. Does every field in the generated `config.json` have a real runtime consumer?

## Scope

Applies to `tiiny_export/exporters/<family>/<model>/`: `exporter.py`, `specs.py`, `config_builder.py`, `craft/`, and optional `cpu_onnx` helpers.

## Rules

### R1. Per-Model Directory Isolation
- One model family lives in one directory under `tiiny_export/exporters/<family>/<model>/`.
- Do **not** import from sibling model directories (`from ..other_model import ...`). Shared mechanics belong only in `tiiny_export/exporters/common/` (or a family-level `common/` when explicitly shared by design).
- Deleting a model directory (plus its `registry.py` entry) must not break any other exporter.

### R2. Thin Orchestration & Flat `craft/` Layout
- `exporter.py`: orchestration only — register components, invoke build groups, record artifacts, package, and build config. No weight loading, tensor math, or MLIR graph construction.
- `specs.py`: model specs, bucket sizes, compile options, and `ComponentSpec` declarations (`kind` in `craft`, `cpu_onnx`, `runtime`). Never hardcode internal machine paths like `/data/model/...`; use clean HuggingFace model IDs as defaults.
- `config_builder.py`: builds runtime `config.json` strictly from `ArtifactRegistry` and specs.
- `craft/`: holds `model.py` (Craft layers), `graph.py` (graph & schedule builder), `weights.py` (`CraftWeightResolver` / `TensorTransform`), `export.py` (build-group pipeline & diagnostic CLI), and `specs.py` (Craft component specs). Do not create empty placeholder directories (`native/`, `wrappers/`, `validation/`).

### R3. Craft-Only NPU Path
- Every NPU component (`kind="craft"`) compiles through `tiiny_craft` (`CraftBuildGroup` / `CraftBundle`).
- Do **not** import or reintroduce `xhquant`, `xhquanttool`, `BaseModelExporter`, `BaseSimpleExporter`, `DynamicModule`, or HMONNX/HMCC pipelines.
- `CraftBundle` materializes all declared buckets into HMM + `ports.json` + unified `<component>/{weights.bin,weights.bin.json}` manifests; never record fake ONNX paths.

### R4. Graph Compute vs Tensor Assets
- Compute layers (`Linear`, `Conv`, `Norm`, `Attention`, `MoE`, `RoPE` kernels) belong in compiled Craft graphs, never shipped as raw runtime weight assets without explicit human approval.
- Static lookup tables and token/position assets (e.g., `token_embedding`, `image_newline`, `view_seperator`) are saved as `.safetensors` (not `.npy` or `.pt`), declared in `specs.py`, and referenced by relative path in `config.json`.

### R5. Minimal, Honest `config.json`
- Emit only fields actually consumed by the runtime (`tiiny_example` or downstream runtimes). Do not dump raw HuggingFace `config.json` blobs or dead legacy keys.
- Any shape, padding, bucket, or layout change made at export time must be published in `config.json` and reflected in the matching runtime in the same change.

### R6. Fixed Default Quantization Policy
- Preserve established per-model default precision and `--quant-groups` behavior across refactors.
- Never silently change bit-widths, group sizes, or KV cache precision inside a layout or style change; precision changes must be explicit, motivated, and validated against the source checkpoint.

## Pre-Check & Post-Check

- **Pre-check (before editing)**: Verify the target model's `specs.py`, `exporter.py`, `config_builder.py`, and `craft/` files; confirm which runtime consumes its `config.json`.
- **Post-check (before finishing)**:
  - No cross-model sibling imports (R1) and no `/data/model/` defaults (R2).
  - No `xhquant` / HMONNX imports or dead directories (R3).
  - Assets are `.safetensors` and compute stays in Craft graphs (R4).
  - `config.json` keys match runtime consumers (R5) and default quantization is unchanged unless explicitly requested (R6).
  - `ruff check` and targeted `pytest` pass on touched files.
