# Exporter Architecture and Refactoring

Use this guide when organizing or refactoring exporter architecture.

Read the [pipeline architecture](../architecture.md) first. Use [Exporter Conventions](conventions.md) for names and file order, [Export Planning](planning.md), [Native Craft Backend](craft.md), and [Export Debugging](debugging.md) for the affected tasks.


## Target Shape

Organize each model family with unidirectional dependencies from `specs.py`:

| Path | Responsibility |
|---|---|
| `specs.py` | SDK-free component topology, capacities, buckets, and runtime asset specs (`MODELS`) |
| `exporter.py` | Stage orchestration (`BaseComponentPipelineExporter`), asset copying, and config building |
| `config_builder.py` | Domain-specific runtime `config.json` from `specs.py` and `ArtifactRegistry` (never imports `.craft.*`) |
| `craft/specs.py` | SDK-free `ComponentSpec`, `CraftBuildGroup`, quantization options, and `make_craft_bundle_exporter(...)` |
| `craft/export.py` | `CraftExportPipeline` subclass implementing `graph_entries()` plus `export_craft_bundle` and CLI `main()` |
| `craft/weights.py` | `CraftWeightResolver` subclass using shared `index_safetensors_dir` / `index_safetensors_file` |
| `craft/graph.py` | All `build_*` graph I/O boundaries, single-source port contracts, and cross-graph cache checks |
| `craft/<component>.py` | `nn.Module` / `nn.Model` layers and `compose_*` helpers (imports `common.craft.graph.GraphBuilder`, never sibling `.graph`) |
| `*_cpu_export.py` | Optional CPU ONNX export and expected-path entry points (free of legacy quantizers) |
| `native/` | Optional source-equivalent modeling helpers |

Small exporters can keep these responsibilities in fewer files without creating empty directories. Repository-wide boundaries and invariants are defined in [AGENTS.md](../../AGENTS.md).

## Common Infrastructure

Reuse these existing modules; inspect their source for current interfaces:

- [component_spec.py](../../tiiny_export/exporters/common/component_spec.py): `BucketSpec`, `AssetSpec`, `CraftBuildGroup`, `ComponentSpec`, and `ArtifactRegistry`.
- [component_pipeline.py](../../tiiny_export/exporters/common/component_pipeline.py): `BaseComponentPipelineExporter`.
- `exporters/common/craft/` (`pipeline.py` with `GraphEntry` and `CraftExportPipeline`, `graph.py`, `dynamic.py`, `weights.py`, `schedule.py`, `windowing.py`, `build.py`).

## Component Specs

Declare every stage in `craft/specs.py` and `specs.py`:

- component name and artifact key
- kind: `craft` (native Craft), `cpu_onnx`, or `runtime`
- export function (`make_craft_bundle_exporter(...)` for Craft groups)
- bucket/profile parameters
- quantization options (`quantization_options`)
- copied assets (`AssetSpec`) and runtime dependency flags

The top-level exporter should consume specs and an artifact registry, not hand-maintain one instance variable per artifact.

### Native build groups

Use `CraftBuildGroup` when several logical components must compile and publish
together, for example prefix and target DiT graphs sharing one weight binary.
Declare logical `ComponentSpec` entries and implement `_build_craft_groups()` in
the model exporter. Group declarations and bucket policy stay in model-local
specs. Their lazy backend entry point returns a `CraftBundle` of materialized
`CraftComponent` records and explicitly referenced shared weight packages; it must not assemble root runtime config or commit a
second manifest. The common publisher validates the whole group, installs its
declared deployment files in place and updates the registry. If installation or
manifest commit fails, it restores prior files. Diagnostic inputs stay in work.
Stage selection names the group; config builders continue to query
logical component keys. Single-component exporters use the same Bundle result and are normalized to one-member groups.

### Parameter Flow and Cache Hygiene

- **Single source of truth for static topology**: keep fixed buckets, capacities, window sizes, and model limits in `specs.py`; do not shuttle static topology values through `CraftBuildGroup.params`, `CraftExportPipeline.__init__`, `worker_kwargs()`, or debug CLI flags unless an external caller genuinely overrides them.
- **Strict per-group scoping**: each `CraftBuildGroup` declares only the `params`, `checkpoint_configs`, and resolver checkpoint directories it actually reads so changes to one tower do not invalidate caches or hash `.safetensors` of unrelated towers.
- **Explicit failure over dead fallbacks**: remove ghost fields/helpers from `specs.py`; in `config_builder.py`, keep port-contract checks (`dynamic_component_keys`) and raise `RuntimeError` on missing required ports instead of keeping retired static fallback branches.

See [Craft Graph Modules](conventions.md#craft-graph-modules) for module layout and coding style rules.

## Component Module Contract

Keep `craft/export.py` focused on `CraftExportPipeline`: override `graph_entries()` to return declarative `GraphEntry(name, builder)` pairs instead of maintaining separate `build_graph()` / `build_graphs()` branches, and expose `export_craft_bundle(...)` (standalone `main()` is optional; if defined, guard it with `if __name__ == "__main__": main()`).

CPU ONNX helper modules (`*_cpu_export.py`) expose `export_component(...)`, an expected-path function accepting the same bucket parameters, and `main(argv=None)`.

For Craft bundles and CPU ONNX artifacts, each stage records outputs in `artifacts.json` before advancing. Model exporters declare ordered asset-copy and postprocessing callbacks through `_build_model_post_steps()`. The component pipeline appends runtime-only asset copying, config validation/generation and manifest persistence; do not splice parent callback lists by index.

## Atomic CLI and Manifests

Use separate intents for exporter workflows:

- `export`: run complete export stages and build a complete runtime package.
- `stage`: run only named stages, update `artifacts.json`, and skip config generation unless `--package` is set.
- `package`: load `artifacts.json` and generate package assets/config without rerunning exports.
- `list-stages`: show available stage names.

Persist artifacts in `artifacts.json` with active HMM paths, ports files, and weight package manifests. Complete config generation validates required artifacts and fails explicitly when the manifest is partial.

## Validation Requirements

Run the repository regression suite under `tests/`:

- `test_architecture_guards.py`: R1 cross-model isolation, R3 zero legacy quantizer imports, SDK-free `specs.py` / `craft/specs.py` / `config_builder.py` / `exporter.py`, unidirectional `config_builder` (never importing `.craft.*`), and `__main__` guards on `craft/export.py` when `main()` is defined.
- `test_specs_and_groups.py`: spec and build-group construction across all registered model types, plus locked default W4/W8 quantization options.
- `test_config_builders_golden.py`: golden `config.json` snapshots across representative families.
- `test_common_craft_primitives.py`: shared helpers in `common/craft/`.

## Review Checklist

- `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py` import cleanly without the compiler SDK.
- `config_builder.py` does not import `.craft.*`.
- `exporter.py` is short and orchestration-focused.
- `craft/export.py` uses `GraphEntry` / `graph_entries()`, exposes `export_craft_bundle(...)`, and (when defining `main()`) guards it with `if __name__ == "__main__":`.
- Dynamic request logic remains in runtime.
- Existing model types still register through `create_exporter(model_type, **kwargs)`.
- `CraftBuildGroup` `params`, `checkpoint_configs`, and weight resolver directories are scoped per group, static topology stays single-sourced in `specs.py`, and Craft modules follow [Craft Graph Modules](conventions.md#craft-graph-modules).
