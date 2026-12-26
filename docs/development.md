# Exporter Development

An exporter delivers a compilable, packageable, restartable artifact set. Start with the [pipeline architecture](architecture.md); use the [engineering guide index](exporter/README.md) to read only the topics needed for the task.

## Add or Port an Exporter

1. Run or inspect the native demo and record inputs, outputs, dependencies, and a reproducible reference.
2. Use [Export Planning](exporter/planning.md) to split runtime, CPU ONNX, and native Craft NPU components and choose buckets, tiling, precision, and assets.
3. Follow [Exporter Conventions](exporter/conventions.md) for model-type, stage, artifact and class names, then [Exporter Architecture](exporter/architecture.md) to keep `specs.py` as the unidirectional root for `craft/specs.py`, `config_builder.py`, and `exporter.py`.
4. Implement the NPU path under `<model>/craft/` using [Native Craft Backend](exporter/craft.md): declare graphs in `GraphBuilder` modules (`common/craft/graph.py`), implement `CraftExportPipeline.graph_entries()`, bind weights via `CraftWeightResolver` (`common/craft/weights.py`), and publish `CraftBuildGroup` specs in `craft/specs.py` with `make_craft_bundle_exporter`.
5. Compare native vs Craft graph and compiled HMM outputs across affected buckets and tile boundaries. Use [Export Debugging](exporter/debugging.md) to locate differences.
6. Apply [Graph Optimization](exporter/optimization.md) where compiler evidence shows a benefit, then repeat affected correctness and compile checks.
7. Register the model type in [registry.py](../tiiny_export/exporters/registry.py), preserving version bounds and lazy imports. Run `ruff check tiiny_export` and `pytest` (the `tests/` suite: architecture guards, spec discovery, and config-builder golden snapshots), and add or update the [model page](contributing.md).
8. Verify stage reruns, expected-path behavior, asset handling, and complete packaging from the manifest. Test the resulting runtime config and required asset paths.

## Detailed Responsibilities

Directory and component contracts are maintained in [Exporter Architecture](exporter/architecture.md), including [component module contracts](exporter/architecture.md#component-module-contract). Shared LLM input contracts and model-specific RoPE layouts are documented in [LLM ABI](models/common/llm-abi.md) and [RoPE in Exported Graphs](models/common/rope.md).

Repository-wide invariants and authorization boundaries remain in [AGENTS.md](../AGENTS.md). Common command syntax is maintained in the [CLI Reference](reference/cli.md).
