---
name: npu-vector-alignment
description: Keep tiiny_craft NPU graphs aligned to the XH2 64-element vector width. Use when seeing non-64-aligned RoPE/rotary dims, awkward binary or reduce shapes (96, 100, 12, prime tails), slow RVV tail-rearrange paths, per-element gather/concat/slice chains, depthwise kernels failing quantization grouping, or when deciding between in-graph padding versus aligning weights, embeddings, or buckets at export time via TensorTransform.
---

# NPU Vector Alignment

- Before changing a non-64-aligned layout or investigating RVV/tail kernels, read [NPU Vector Alignment](../../../docs/exporter/optimization.md#npu-vector-alignment).
- For partial RoPE, depthwise weight grouping, static slices, or baked angle tables, read the [XH2 Worked Cases](../../../docs/exporter/optimization.md#worked-cases).
- When aligning weights at export time, apply the transform in `CraftWeightResolver` ([Weight Binding](../../../docs/exporter/craft.md#weight-binding)) and publish any ABI change in `config.json`.
