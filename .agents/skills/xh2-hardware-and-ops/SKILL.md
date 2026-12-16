---
name: xh2-hardware-and-ops
description: XH2 NPU hardware architecture, 64-element vector alignment, SSFP/SEFP/G32E8 formats, SATURATE (±65504) overflow semantics (where isfinite passes), double -65504 masking, RVV-only ops (bitwise/logical/mod/CumSum/Gather/Scatter), and native tiiny_craft operator selection/boundaries. Use when designing Craft graphs, choosing native operators, diagnosing RVV tail fallbacks or silent FP16 saturation, fixing non-64-aligned dims, or checking unsupported operator modes.
---

# XH2 Hardware Architecture and Operator Selection

XH2 is a dual-core, multi-tile NPU with dedicated matrix, vector, nonlinear LUT, and DMA macro engines. Graphs perform well when tensor layouts, pack formats, and operator choices map cleanly to those macro engines instead of falling back to the RISC-V vector (RVV) soft core.

## XH2 Hardware Mental Model

| Resource | Specification | Graph & Exporter Implication |
|---|---|---|
| Compute topology | Up to 2 cores, 4 tiles/core (8 tiles max), 4 RISC-V harts/tile (`1400 MHz`) | Each tile has 1 macro queue; RVs issue async macro cmds. Large shapes benefit from dual-core tiling (`preferred_static_attention_config`). |
| Tensor Engine (TE) | 4 CIM macros/tile (`3x3x32x64` MACs/macro), ping/pong dual Weight Buffer (WB) | Default **SSFP4–8** weights + **SEFP8** (`G32E8`, `nshare=64`) inputs; `SSFPLinear` & grouped `SSFPConv2d` require `Ci % 64 == 0`, `Co % 32 == 0`. |
| Vector Pipeline (VP) | `VP0..VP3` per tile, **64 elements per vector instruction** | Fast axis (`C`) multiples of 64 avoid RVV tail-rearrange fallbacks. |
| Nonlinear + LUT | Native NL unit with **280-entry FP16 LUT** (`[259]` values + `[11]` cuts + `[10]` scales) | Prefer native `Softmax`, `SiLU`, `SnakeBeta`, `MoeBlock`, `GRUScan`/`LSTMScan` over hand-rolled piecewise approximations. |
| **VP / RVV Hazard** | Same-indexed **RVV** and **VP** share hardware (`VP_RVV_LOCK`) | RVV and VP **cannot run concurrently** on the same lane, and RVV uses `streaming_port`. Keep hot paths off RVV (avoid RVV-only ops like bitwise/logical/`mod`/`CumSum`/`GridSample` on large tensors). |
| On-chip SRAM (SM) | **4 MiB/tile** (32 banks x 128 KiB, `64B` block, `16B` addr unit, bank-interleaved) | Each tile's SM is private; cross-tile/core data moves via DMA. Oversized activations require runtime tiling. |
| DDR (GM) | ~95 GB/s (1 core) / ~131 GB/s total (2 cores) | Avoid redundant high-bit transfers, 32-bit transposes (~8x slower), and per-layer layout churn. |
| Saturating arithmetic | Most FP16/INT ops lower to `SATURATE` (clamping overflow to `±65504`) | Overflow rarely produces `Inf`/`NaN` — checking `isfinite()` alone is misleading; masks add `-65504` twice so even `+65504` scores saturate to `-65504`. |

## Alignment & Irregular-Indexing Core Rules

1. **Fix alignment where the tensor is produced, not where it is consumed.** Permute/widen weights via `TensorTransform` in `CraftWeightResolver`, widen host RoPE angle buffers, or choose 64-aligned buckets so the graph receives aligned inputs.
2. **Never add a standalone `Pad`, `Concat`, or `Slice` solely to align.** Moving bytes every forward costs more than the tail it removes; only let alignment ride along inside weights, baked constants, or host-prepared buffers.
3. **Prefer export-time static computation over in-graph work.** Bake static `cos`/`sin` tables, fold constant transforms into `CraftWeightResolver`, and use explicit static slices instead of generic `chunk`/`split` chains.
4. **Keep the ABI honest.** Publish any alignment-driven shape or layout change (e.g., wider `rope_cos`, padded embeddings) in `config.json` and update the runtime in the same change.
5. **Inspect IR and codegen, not just numerical parity.** Check `<block>.readable.mlir` for extra `Slice`/`Concat`/`Pad` ops and inspect `output.codegen.json` for unexpected RVV/tail kernels.
6. **Question every `Gather`/`Scatter` before emitting it.** First check whether it can be expressed as contiguous, compile-time-known data + static `Slice` (or export-time `CraftWeightResolver` layout). If `Gather`/`Scatter` is unavoidable and touches large tensors, benchmark on **XH2 ASIC** whether splitting into `NPU compute -> host Gather/Scatter -> NPU compute` beats running it on NPU.

## Reference Guides & Authoritative Sources

Read the private reference for the decision you are making:

- [XH2 Architecture, Memory, Layouts & Pack Formats](references/xh2-architecture.md) — execution units, `VP_RVV_LOCK`, SM/GM memory model, 32-bit transpose cost, alignment table, and `G32E8` / `G32E8S11` contracts.
- [Operator Selection & Hard Boundaries](references/operator-selection.md) — PyTorch-to-`tiiny_craft` op mapping, RVV-only ops & implicit RVV fallback triggers, and explicit rejection boundaries.
- [Graph Optimization & Worked Cases](../../../docs/exporter/optimization.md#npu-vector-alignment) — partial RoPE 96-of-128 permutation, depthwise quant-group widening, and baked angle tables.
- Authoritative `tiiny_craft` docs (read-only): [CAPABILITIES](../../../tiiny_export/vendor/tiiny_craft/CAPABILITIES.md) (261 ops, 31 modules), [KNOWN_LIMITATIONS](../../../tiiny_export/vendor/tiiny_craft/KNOWN_LIMITATIONS.md), [ARCHITECTURE](../../../tiiny_export/vendor/tiiny_craft/ARCHITECTURE.md), and [Operator Reference](../../../tiiny_export/vendor/tiiny_craft/docs/operator-reference.md).

Cross-skill routing:
- Fixing accuracy or overflow without falling back to 16-bit → load `xh2-precision-tuning`.
- Profiling and optimizing end-to-end XH2 ASIC latency → load `xh2-performance-optimization`.
- Verifying compiled ops/graphs → load `export-debugging` (ASIC-first; never default to slow ISIM).
- Enforcing directory, boundary, and graph-style rules → load `exporter-porting-style`.
