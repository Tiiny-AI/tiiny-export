---
name: exporter-porting-style
description: Enforce normative tiiny_export exporter rules R1-R8. Covers per-model isolation (R1), thin orchestration and SDK-free boundaries (R2), Craft-only NPU path (R3), compute-in-graph vs safetensors assets (R4), minimal honest config.json (R5), fixed quantization without blanket 16-bit fallbacks (R6), Craft graph style and cache hygiene (R7), and ASIC-first validation and docs closure (R8). Use before editing and before completing any work under tiiny_export/exporters/<family>/<model>/.
---

# Exporter Porting Style (R1–R8)

An exporter is a per-model port of one upstream architecture, not a cross-model framework.
Duplication between models is cheap; a leaky abstraction shared across unrelated models is expensive.

| Contract | Rules | Failure it prevents |
|---|---|---|
| Isolation: one model directory, no sibling imports | R1 | a port that cannot be deleted or reviewed alone |
| Layout & import boundaries: flat `craft/`, SDK-free top-level files | R2 | importing `tiiny_ir`/`torch` during spec discovery or CLI startup |
| NPU path: native Craft only, shared weights | R3 | reintroducing HMONNX/HMCC/`xhquant` or per-bucket weight duplication |
| Graph vs assets: compute in Craft, static tables in `.safetensors` | R4 | runtime reimplementing layers or mutating checkpoints on disk |
| Runtime contract: minimal `config.json` matching runtime | R5 | config drift, copied graph ABI, or stale prose/templates |
| Quantization: locked defaults, no blanket 16-bit fallbacks | R6 | silent precision regressions or throughput collapse |
| Graph style & cache hygiene: single style, RAII modules, scoped groups | R7 | mixed builder styles, `nn.Module()` mutation, or cross-tower cache invalidation |
| Validation & closure: ASIC-first verification, guards, registry/docs | R8 | unverified graphs, slow simulator abuse, or drifted model docs |

## Scope

Applies to all files under `tiiny_export/exporters/<family>/<model>/` (`exporter.py`, `specs.py`, `config_builder.py`, `craft/`, optional `*_cpu_export.py`, `native/`), plus `registry.py` and `docs/models/<family>/<model>.md` when adding or modifying models.

## Normative Rules (R1–R8)

### R1. Per-Model Directory Isolation
- One model family lives in one directory under `tiiny_export/exporters/<family>/<model>/`.
- Do **not** import from sibling model directories (`from ..other_model import ...`). Shared mechanics belong in `tiiny_export/exporters/common/` only (and `common/` must never contain single-model special cases).
- Deleting a model directory plus its `registry.py` entry must not break any other exporter.

### R2. Thin Orchestration, Flat `craft/` Layout & SDK-Free Boundaries
- `exporter.py`: orchestration only — register components, wire build groups, record artifacts, package, and build config. No weight loading, tensor math, dummy tensors, or MLIR graph construction.
- `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py`: **must be SDK-free and torch-free at top-level import time** (no top-level `tiiny_ir`, `tiiny_craft`, `mlir_hmcc`, or `torch`).
- Unidirectional dependency: **`config_builder.py` must never import `.craft.*`** (use `exporters.common.craft.dynamic` helpers only).
- `specs.py`: clean HuggingFace IDs as defaults — never hardcode internal paths like `/data/model/...`.
- `craft/`: holds `specs.py`, `export.py` (with `if __name__ == "__main__":` guard if `main()` is defined), `weights.py`, `graph.py`, and `<component>.py` / `model.py`. Do not create empty placeholder directories (`native/`, `wrappers/`, `validation/`). Keep `craft/__init__.py` lazy.

### R3. Craft-Only NPU Path & Shared Weight Pool
- Every NPU component (`kind="craft"`) compiles through `tiiny_craft` (`CraftBuildGroup` / `CraftBundle`).
- Do **not** import or reintroduce `xhquant`, `xhquanttool`, `BaseModelExporter`, `BaseSimpleExporter`, `DynamicModule`, or HMONNX/HMCC pipelines. CPU-only ONNX helpers (`kind="cpu_onnx"`) must stay free of `xhquant`.
- `CraftBundle` materializes all declared buckets into `<component>.hmm`, `<component>.ports.json`, and unified shared `<component>/{weights.bin,weights.bin.json}` (`require_shared=True`); never record fake ONNX paths.

### R4. Graph Compute vs Static Tensor Assets
- Compute layers (`Linear`, `Conv`, `Norm`, `Attention`, `MoE`, `RoPE`) belong in compiled Craft graphs, never shipped as raw runtime weight files without explicit human approval.
- Static lookup tables (e.g., `token_embedding`, `image_newline`, `view_seperator`) are saved as `.safetensors` (`{"weight": ...}`, detached contiguous CPU tensors), never `.npy`, `.pt`, `.pth`, `.npz`, or `.bin`.
- Never mutate checkpoint files on disk; express permutations, scaling, and padding via `TensorTransform` inside `CraftWeightResolver`.

### R5. Minimal, Honest `config.json`
- Emit only fields actually consumed by the runtime (`tiiny_example` or downstream runtimes) — one key per runtime decision (artifact path, policy, allocation size).
- Never dump raw HuggingFace config blobs, copy graph ABI (input/output names, shapes, dtypes), or store prose notes / naming templates.
- Any export-time shape, padding, bucket, or layout change must be published in `config.json` and accompanied by the matching runtime update in the same change.

### R6. Fixed Default Quantization & No Blanket 16-Bit Fallback
- Preserve established per-model W4/W8 and `--quant-groups` defaults across refactors.
- Never silently escalate to `ActivationQuantization(bits=16)` (`A16`), `HMFP(16, 16)`, `precision=None`, or FP16 KV cache to mask minor numerical diffs; follow [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) Stages 1–4 first.

### R7. Consistent Graph Style, RAII Modules & Cache Hygiene
- **One graph style per model directory**: use either declarative `@program`/`@component` (`define(...)`) OR explicit `tir.GraphBuilder` (`craft/graph.py` + `compose_*`) — never mix both.
- **Single-source graph boundaries**: consolidate `build_*` I/O contracts, explicit dict literals (no `dict(zip(...))`), and `finish_graph` in `craft/graph.py`; tower modules import `GraphBuilder` directly from `exporters.common.craft.graph` (never from sibling `.graph`).
- **RAII modules**: instantiate operators and submodules in `__init__` (never inline in `forward`), never mutate attributes/bindings onto bare `nn.Module()` shells, and isolate non-trivial bindings in `_configure_bindings()`.
- **Cache hygiene**: keep static topology single-sourced in `specs.py`; scope `CraftBuildGroup.params`, `checkpoint_configs`, and `CraftWeightResolver` directories strictly to what that build group reads.

### R8. Validation, ASIC-First Verification & Docs Closure
- Pass `ruff check tiiny_export` and repository architecture guards (`tests/test_architecture_guards.py`, `test_specs_and_groups.py`, `test_config_builders_golden.py`).
- Verify Craft IR/ports, weight bindings, and end-to-end numerics on **XH2 ASIC** (not the slow ISIM simulator by default; see [export-debugging](../export-debugging/SKILL.md)).
- Update `tiiny_export/exporters/registry.py` and `docs/models/<family>/<model>.md` whenever model types, stages, buckets, or dedicated options change.

## Forbidden Anti-Patterns

| Anti-Pattern | Why It Is Blocked | Correct Action |
|---|---|---|
| Blanket 16-bit fallback (`A16`, `HMFP(16, 16)`, FP16 KV) | Halves XH2 TE throughput & doubles memory | Follow [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) Stages 1–4 |
| Routine ISIM simulator runs | 10–100x slower than XH2 ASIC | Run `craft.Session` → direct XH2 ASIC ([export-debugging](../export-debugging/SKILL.md)) |
| Standalone `Pad`/`Concat`/`Slice` for alignment | Adds per-forward byte movement | Align at producer via `TensorTransform` / buckets ([xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md)) |
| Model special cases inside `exporters/common/` | Breaks R1 isolation & pollutes shared infra | Keep model hacks in `<family>/<model>/` |
| Copying graph I/O names/shapes/dtypes into `config.json` | Drifts on re-export (R5) | Let runtime read `ports.json` / HMM metadata |
| Modifying checkpoint files on disk | Breaks native HF reference parity (R4) | Use non-destructive `TensorTransform` in `craft/weights.py` |

## Pre-Check & Post-Check Gate

Run the detailed mechanical checklist in [Rules & Gate Checklist](references/rules-checklist.md) before starting and before finishing any exporter edit.
