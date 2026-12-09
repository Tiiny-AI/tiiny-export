---
name: craft-graph-authoring
description: Author or review native tiiny_craft NPU graphs and weight bindings in tiiny_export. Use when implementing or editing <model>/craft/{model,graph,weights,export,specs}.py, declaring tiiny_ir/tiiny_craft layers (RMSNorm, RoPE, attention, GQA/MLA, linear/recurrent attention, MoE, DiT, ViT, VAE), configuring CraftBuildGroup schedules and shared KV/state cache ports, writing CraftWeightResolver and TensorTransform rules, or configuring QuantPrecision and per-group quantization.
---

# Craft Graph Authoring

- Before writing or reviewing a Craft exporter, read [Craft MLIR Backend](../../../docs/exporter/craft.md).
- For graph module layout, single-source I/O boundaries, RAII submodules, and coding style patterns, read [Craft Graph Modules](../../../docs/exporter/conventions.md#craft-graph-modules) and [Parameter Flow and Cache Hygiene](../../../docs/exporter/architecture.md#parameter-flow-and-cache-hygiene).
- For graph schedules, `CraftBuildGroup`, and `ports.json` contracts, read [Schedule Form](../../../docs/exporter/craft.md#schedule-form) and [Graph Interface](../../../docs/exporter/craft.md#graph-interface).
- For checkpoint loading, weight packing, and `TensorTransform` rules, read [Weight Binding](../../../docs/exporter/craft.md#weight-binding).
- For quantization groups and precision settings, read [Precision](../../../docs/exporter/craft.md#precision).
- For non-64-aligned dimensions or weight/bucket alignment, read [NPU Vector Alignment](../../../docs/exporter/optimization.md#npu-vector-alignment).
