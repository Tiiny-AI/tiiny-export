---
name: craft-graph-authoring
description: Author or review native tiiny_craft NPU graphs and weight bindings in tiiny_export. Use when implementing or editing <model>/craft/{model,graph,weights,export,specs}.py, choosing @program/@component vs GraphBuilder styles, declaring CraftBuildGroup bundles and KV/state cache ports, or writing CraftWeightResolver and TensorTransform rules.
---

# Craft Graph Authoring

Build native XH2 graphs cleanly by separating module layers, graph I/O boundaries, weight transforms, and build-group orchestration.

## Prerequisite Skills (Load Before Editing)

- [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) — XH2 hardware units, 64-element alignment, and `tiiny_craft` op selection/limits.
- [exporter-porting-style](../exporter-porting-style/SKILL.md) — normative R1–R8 rules (SDK-free boundaries, RAII modules, cache hygiene, no mixed styles).
- [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) — mandatory before altering any bit-width, `ActivationQuantization`, `HMFP`, or KV cache precision.

## 1. Choose One Graph Style (Never Mix Within a Model)

- **Declarative `@program` / `@component` (`define(...)`)**: single-tower models with uniform layer loops, no dynamic token windowing, and no explicit workspace buffer reuse (e.g., dense/MoE LLMs, encoders).
- **Explicit `tir.GraphBuilder` (`craft/graph.py` + `compose_*`)**: multi-tower models, `graph.loop` / `graph.view` dynamic token windowing, explicit `graph.buffer` reuse, cross-graph shared KV/state caches, or heterogeneous segments (DiTs, hybrid LLMs, TTS).

## 2. Module & Boundary Layout

- **`craft/specs.py`**: SDK-free `ComponentSpec`, `CraftBuildGroup`, `quantization_options`, and `make_craft_bundle_exporter(...)`. Keep static topology single-sourced in `<model>/specs.py`.
- **`craft/graph.py`**: single source for all `build_*` graph boundaries, explicit input/output dict literals (never `dict(zip(...))`), `finish_graph`, `CACHE_PORT_FORMAT`, and cache layout checks.
- **`craft/<tower>.py` / `craft/model.py`**: `nn.Module` / `nn.Model` definitions and pure `compose_*` helpers. Import `GraphBuilder` directly from `exporters.common.craft.graph` (never from sibling `.graph`).
  - Follow RAII: instantiate ops and typed submodules inside `__init__`, never inline in `forward` and never mutate attributes onto bare `nn.Module()` shells.
  - Keep `nn.Model.forward` positional-or-keyword without default values (`Module.as_block()` requirement).
- **`craft/export.py`**: `CraftExportPipeline` subclass returning declarative `GraphEntry(name, builder)` pairs from `graph_entries()`, plus `export_craft_bundle(...)` (and `__main__`-guarded `main()` if present).

## 3. Weight Binding & Shared Packaging Lifecycle

1. **Metadata-only compilation**: `build_graphs()` reads configs and tensor headers only — never load checkpoint payloads during graph capture.
2. **Non-destructive transforms**: implement permutations, scaling, and padding as `CheckpointBinding` / `TensorTransform` rules inside `CraftWeightResolver` (`craft/weights.py`) so checkpoints on disk stay untouched. Include any transform parameter in `source_fingerprint()`.
3. **Group scoping**: scope `CraftBuildGroup.params`, `checkpoint_configs`, and resolver `checkpoint_dirs` strictly to what that group reads.
4. **Shared weights (`require_shared=True`)**: all buckets in a build group compile first, then real weights materialize once into `<component>/{weights.bin,weights.bin.json}`.
5. **Dual-core attention & KV helpers**: reuse `preferred_static_attention_config()`, `kv_cache_ports`, and `pack_kv_if_hmfp8` from `exporters/common/craft/dynamic.py` rather than hand-coding tile/head heuristics.

## Detailed Docs

- [Craft MLIR Backend](../../../docs/exporter/craft.md) — [Schedule Form](../../../docs/exporter/craft.md#schedule-form), [Graph Interface](../../../docs/exporter/craft.md#graph-interface), [Weight Binding](../../../docs/exporter/craft.md#weight-binding), [Precision](../../../docs/exporter/craft.md#precision).
- [Craft Graph Modules](../../../docs/exporter/conventions.md#craft-graph-modules) and [Parameter Flow and Cache Hygiene](../../../docs/exporter/architecture.md#parameter-flow-and-cache-hygiene).
