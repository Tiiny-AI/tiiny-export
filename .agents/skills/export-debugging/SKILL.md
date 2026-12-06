---
name: export-debugging
description: Diagnose and fix tiiny_export Craft compilation, weight binding, and runtime contract bugs. Use when seeing tiiny_ir/MLIR lowering or compilation errors, CraftWeightResolver or TensorTransform mismatches, ports.json or KV/state cache layout errors, shape mismatches, NaN/Inf outputs, numerical mismatches versus HuggingFace checkpoints, quantization accuracy drops, RoPE or mask bugs, or broken runtime config.json paths.
---

# Export Debugging

- Start with [Native Craft Export Diagnostics](../../../docs/exporter/debugging.md#native-craft-export-diagnostics) and [Symptom Routing](../../../docs/exporter/debugging.md#symptom-routing).
- For diagnostic IR dumps and parameter/weight inspection, read [Diagnostic IR Layout](../../../docs/exporter/craft.md#diagnostic-ir-layout) and [Weight Binding](../../../docs/exporter/craft.md#weight-binding).
- For cache offsets, RoPE, masks, or numerical mismatches, read [Attention State and Layout](../../../docs/exporter/debugging.md#attention-state-and-layout) and [Quantization Accuracy](../../../docs/exporter/debugging.md#quantization-accuracy).
- For environment or packaging recovery, read [Troubleshooting](../../../docs/troubleshooting.md).
