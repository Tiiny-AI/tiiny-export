---
name: xh2-performance-optimization
description: XH2 ASIC performance optimization in strict top-down order using tiiny_runtime and Craft diagnostics: runtime/host boundary (Wall vs H2D/D2H vs kernel_seconds, device-resident state, slice transfers) first, computation graph optimization (actual bit-widths, fusion/pruning, 64-alignment, RVV avoidance, preferred_static_attention_config) second, and isolated single-block/op ASIC timing and codegen inspection last.
---

# XH2 Performance Optimization (Top-Down)

Only optimize graphs that already pass functional and numerical correctness checks. Follow a **strict top-down order**: fix **Runtime/Host** and **Computation Graph** bottlenecks first, and move to **isolated single-block/single-op ASIC timing and low-level codegen inspection last**—only after runtime-level and graph-level inefficiencies are exhausted.

> **Hard Rule**: Do **not** jump straight into single-block/op micro-benchmarking or low-level codegen tuning before auditing Stage 1 (Runtime/Host) and Stage 2 (Computation Graph / IR). Runtime and graph fixes are safer, cheaper, and usually dominate the speedup.

## Stage 1 — Runtime & Host Boundary (Do First)

Decompose end-to-end ASIC timing using `tiiny_runtime` / `CraftSession` (`HmSession`) into **Host pre/post**, **H2D/D2H copies** (`set_input` / `output`), and **NPU execution** (`session.kernel_seconds`, measured around `model.run()` + `model.sync()`):
- **Host / H2D / D2H dominates (`Wall >> kernel_seconds`)**:
  - Keep KV caches and recurrent states device-resident across steps (`configure_state`, `share_caches`, `set_runtime_input`) instead of copying back to host.
  - Use `tiiny_runtime` on-device primitives: `zero_input` (fast device zero-fill), `copy_input_slice` (D2D copy), and `set_input_slice` / `get_output_slice` to transfer only active slices rather than full padded capacity buffers.
  - Hoist static RoPE/mask preparation outside per-step loops; benchmark `NPU -> host Gather/Scatter -> NPU` vs on-NPU for unavoidable large `Gather`/`Scatter` ([xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md)).
- **Launch / sync overhead dominates**: merge fragmented tiny static subgraphs into fewer graph launches per step.

## Stage 2 — Computation Graph & Export-Time Optimization (Primary Lever)

Audit `<block>.readable.mlir`, `ports.json`, `weights.bin.json`, and `output.codegen.json` statically before isolating individual operators:
- **Actual compiled bit-widths**: verify W4/W8 SSFP, SEFP8 (`A8`), HMFP8 KV, and 8-bit `FlashAttention` Q/K/V/P actually compiled—eliminate accidental `A16`, FP16 KV, or unpacked weights ([xh2-precision-tuning](../xh2-precision-tuning/SKILL.md)).
- **Fusion & output pruning**: fuse `ReduceMean` into `RMSNorm`/`LayerNorm`, remove `concat -> split/gather/chunk` chains, place QK scale on Q/K after RoPE (never between `QK^T` and softmax), prune unused outputs (last-token gather before `lm_head`, class pruning), and bake static `cos`/`sin` tables ([Graph Optimization](../../../docs/exporter/optimization.md)).
- **Alignment, RVV avoidance & layout hygiene**: enforce 64-element producer-side alignment (`TensorTransform`/buckets, zero standalone `Pad`), eliminate RVV-only ops (`bitwise`/`logical`/`mod`/`CumSum`/`GridSample`) & SM broadcast binary ops, and avoid 32-bit transposes (~8x slower) ([xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md)).
- **SM 4 MiB/tile & Attention / Dual-Core Tiling**: call `preferred_static_attention_config()` (`tiles=(512, 512), head_tile=4` with 1D `(1, 1, 1, K)` mask when `heads >= 8`), use `graph.loop` + `graph.buffer` reuse, and keep buckets/capacities 64-aligned.

## Stage 3 — Single-Block / Single-Op ASIC Isolation & Codegen Inspection (Final Stage)

Enter Stage 3 **only after Stage 1 and Stage 2 are clean** and NPU `kernel_seconds` still exceeds target:
- **Isolate & time on ASIC**: export suspect subgraphs or single blocks as minimal `.hmm` artifacts and time them directly on XH2 ASIC via `tiiny_runtime.load(...)` (`model.run()` + `model.sync()` loops) to pinpoint which block/op accounts for residual latency.
- **Inspect generated code & logs**: check `output.codegen.json`, `compiled/blocks/*/block.mlir`, and `build.log` for residual RVV/tail kernels, redundant `TransLayout` rearrangements, or dual-core `ncore=2` imbalance.

## Controlled ASIC Before/After Acceptance Gate

Apply across every stage: re-measure on the **same XH2 device, input, seed, and bucket** with 1+ warm-up runs followed by 5+ formal runs (use a tight loop of N `run()` + `sync()` calls for sub-2ms blocks to amortize Python overhead); report **median**, min/max, and spread (investigate if variance > 5%). Re-verify end-to-end ASIC numerics and `abs(x) >= 65504` saturation. **Never** claim a speedup from IR op counts alone.

## Reference & Cross-Links

- [Top-Down Optimization & ASIC Benchmarking Protocol](references/profiling-and-bottlenecks.md) — `tiiny_runtime` timing split, Stage 1–3 checklist, bottleneck remedies, and acceptance math.
- [Graph Optimization & Fusion Guide](../../../docs/exporter/optimization.md) — fusion patterns, output pruning, and worked cases.
- [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) — XH2 hardware units, 64-alignment, RVV-only ops, and `Gather`/`Scatter` cost gate.
- [xh2-precision-tuning](../xh2-precision-tuning/SKILL.md) — keeping low-bit W4/W8 + SEFP8 + HMFP8 without losing quality.
- [export-debugging](../export-debugging/SKILL.md) — ASIC-first verification ladder and diagnostic workspace layout.
