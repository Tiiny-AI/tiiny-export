# Model Export Planning

Use this guide before implementing or refactoring a model exporter in `tiiny_export`.

Start with the [pipeline architecture](../architecture.md) and [exporter architecture](architecture.md).

## Workflow

1. Run or inspect the HF/native demo to confirm original behavior, input formats, output shapes, and runtime constraints.
2. Identify original model components, dependencies, parameter-heavy blocks, and dynamic control flow.
3. Classify the architecture and choose a split strategy.
4. Decide which logic remains in runtime, which components export to CPU ONNX (`kind="cpu_onnx"`), and which compile to native Craft NPU (`kind="craft"`).
5. Design each artifact: name, component kind, input tensors, output tensors, shape constraints, buckets/capacities, and weight bindings.
6. Plan graph building blocks (`tiiny_craft.nn` modules, RoPE tables, attention/windowing, KV cache ports, and `TensorTransform` rules).
7. Plan top-level exporter orchestration: `CraftBuildGroup` compilation, CPU ONNX export (if any), asset copy, cleanup, and `config.json`.
8. Plan verification before coding: PyTorch reference vs Craft graph lowering, bucket coverage, tiling boundaries, and final `config.json` paths.

## Architecture Decision Tree

Use this as the first-pass split strategy:

| Architecture | Typical exported artifacts | Notes |
|---|---|---|
| Decoder-only LLM | Decoder graph, optional lm_head, token embeddings as assets | Runtime owns tokenizer, embedding lookup when token IDs are integers, masks, position/cache bookkeeping, sampling loop |
| MoE LLM | Same as dense LLM plus router and experts inside FFN graph | Convert router gates to modules; keep active expert count static when possible |
| VLM | Vision encoder, optional vision-language projection, LLM backbone | Merge projection into LLM graph when shapes are compatible; bucket visual token counts if needed |
| Image generation | Text encoder, transformer/DiT, VAE encoder, VAE decoder | Watch spatial dimensions, bucket or tile large/variable activations |
| Embedding/reranker | Bidirectional LLM backbone, pooling/head | No causal mask; rerankers often prune the output head and gather last-token hidden state before projection |
| Simple single-module | One `CraftBuildGroup` bundle | Suitable for simple CNN, encoder, classifier, or static helper modules |

## Runtime vs NPU

Keep in runtime when logic is dynamic, request-specific, small, or control-flow heavy:

- Tokenizer, processor, feature extraction, scheduler decisions, prompt formatting.
- Integer token embedding lookup when runtime should pass float `input_embeds`.
- Integer timestep embedding when runtime can pass the resulting float tensor.
- Padding, truncation, concatenation, bucketing, and tiling window decisions.
- Dynamic attention mask construction; pass final additive float masks into graphs.
- Sequence offset bookkeeping for KV-cache and multi-turn decode.
- Sampling, beam search, autoregressive loop control, branch selection, adapter selection.
- Value-dependent shape operations such as `arange`, `nonzero`, or branching on tensor values.

Export to native Craft (`kind="craft"`) when work is compute-heavy and shape-stable enough:

- Linear projections, qkv/o projections, output heads with static vocab/class shape.
- Conv, ConvTranspose, patch embedding, VAE cores, codec encoder/decoder blocks.
- Attention after masks, RoPE, cache inputs, and dynamic lengths are normalized.
- MLP/FFN/MoE blocks, router gates, experts, transformer/DiT blocks.
- Small static projections, norms, adapters, and pooling near large graphs when merging does not pull unsupported runtime logic into the graph.

CPU ONNX (`kind="cpu_onnx"`) is appropriate for light CPU-owned helpers, postprocess modules, layout encoders, or components whose operators stay on CPU.

## Exporter Structure

Use `BaseComponentPipelineExporter` with `craft/specs.py` + `craft/export.py` (`CraftExportPipeline`) for every native NPU model family. Express original model control flow as static or dynamic-capacity Craft graphs with explicit input/output/cache ports, checkpoint bindings (`CraftWeightResolver`), and quantization groups (`resolve_weight_groups`).

## Shape and Boundary Rules

A good Craft NPU boundary has explicit tensor inputs/outputs, static or dynamic-capacity bucketed shapes, and most FLOPs inside Linear/Conv/attention/MLP layers.

Move shape-dependent calculations out of the exported graph when practical. Prefer constants derived from export shapes, lookup tables keyed by sequence/image/tile bucket, or explicit graph inputs for runtime values that cannot be precomputed.

If a subgraph output shape depends only on input shapes and the range can be bucketed, it can usually be exported. If output shape depends on tensor values or Python control flow in `forward`, keep that logic in runtime or export separate graphs.

## Tiling

Use runtime tiling when variable spatial/temporal dimensions produce activations near or above practical limits such as `[1, 32, 32768]`, or when full-size VAE/audio/image paths exceed compiler/runtime memory.

Plan:

1. Choose fixed tile input size, output crop size, overlap, and optional bucket set.
2. Let runtime compute tile windows and padding.
3. Run the same HMM on each fixed-shape tile.
4. Crop overlap regions according to stride/receptive field.
5. Concatenate outputs and verify boundary equivalence against non-tiled reference where feasible.

For large upsample/downsample ratios, split into multiple HMMs and tile only the high-resolution portion.

## Precision and Quantization Plan

Choose precision per component and record calibration data, quantization groups, and validation criteria in the export plan. Keep model-specific runtime config schemas; LLM, VLM, audio, image generation, and embedding packages need different fields.

Configure quantization groups and per-layer precision through Craft weight bindings ([Precision](craft.md#precision)); diagnose regressions with [quantization checks](debugging.md#quantization-accuracy).

## Export Plan Template

Produce a plan with:

1. Model family, upstream model id, and original demo entry point.
2. Original components, dependencies, parameter-heavy blocks, and dynamic behavior.
3. Runtime-owned logic.
4. CPU ONNX artifacts (`kind="cpu_onnx"`, if any).
5. Native Craft NPU artifacts (`kind="craft"`) with build groups, graph names, inputs, outputs, capacities, and buckets.
6. Checkpoint weight bindings and `TensorTransform` rules.
7. Tiling or dynamic-capacity strategy.
8. Quantization config (`--int8`, `--quant-groups`).
9. Assets and runtime `config.json` schema.
10. Verification plan: numerical equivalence against HF/source checkpoints, bucket coverage, tiling boundaries, config paths, and `tests/` guards.

For Craft graph authoring and compiler constraints, read [Native Craft Backend](craft.md); for 64-element vector alignment and graph optimization, read [Graph Optimization](optimization.md).
