---
name: model-export-planning
description: Plan tiiny_export model exports by architecture type on the native Craft pipeline. Use when starting or refactoring an exporter; splitting runtime, CPU ONNX, and native Craft NPU components; designing CraftBuildGroup bundles, shape buckets, tiling, precision/quantization config, tensor assets, and runtime config.json contracts for LLM, VLM, OCR, embedding/reranker, or image generation models.
---

# Model Export Planning

- Before implementing or porting an exporter, read [Export Planning](../../../docs/exporter/planning.md).
- For Craft component boundaries, build groups, and artifact contracts, read [Craft MLIR Backend](../../../docs/exporter/craft.md) and [Exporter Architecture](../../../docs/exporter/architecture.md).
- For per-model isolation, asset boundaries, and `config.json` rules, load `exporter-porting-style`.
