# XH2 Hardware Architecture, Memory, Layouts, and Pack Formats

Ground truth derived from HMCC `Xh2Target` and `tiiny_craft` contracts.

## 1. Compute Topology and Execution Model

- **Hierarchy**: up to **2 cores**, **4 tiles per core** (8 tiles max), **4 RISC-V harts per tile** (`1400 MHz` default). `hartId` low 2 bits select tile-local RV0..RV3.
- **Macro vs Micro**: Each tile has **1 macro-instruction queue**. RVs issue asynchronous macro commands (TE, VP, NL, DMA, LD/ST, Resizer) while continuing scalar/vector RISC-V instructions.
- **Engines per tile**:
  - **TE (Tensor Engine)**: 4 CIM macros (`3x3x32x64` MACs/macro) with **ping/pong dual Weight Buffers (WB)** (`getNumOfWeightBuffer() == 2`, `WB_CI_NUM = 3x3x64 = 576`), overlapping weight preload with compute. Note `TE_LOAD_LOCK` and `TE_STORE_LOCK` hardware lane serialization.
  - **VP (`VP0..VP3`)**: 4 vector pipelines per tile executing **64 elements per vector instruction**.
  - **NL + LUT**: nonlinear unit consuming packed **280-entry FP16 LUTs** (`LUTTable(values[259], cut_points[11], scales[10])`).
  - **DMA (`dma_0..3`)**, **LD/ST**, **Resizer**.
- **Critical Hazard — `VP_RVV_LOCK`**:
  - Same-indexed **RVV** (RISC-V vector soft core) and **VP** share underlying execution hardware and **cannot run simultaneously** on XH2.
  - RVV reads/writes SM asynchronously via `streaming_port`.
  - **Exporter takeaway**: Any shape, broadcast, transpose, or unsupported op that falls back to RVV tail kernels slows down the op itself *and* stalls parallel VP lanes.

## 2. Memory Hierarchy and Bandwidth

| Memory | Scope & Capacity | Exporter Design Impact |
|---|---|---|
| **SM (On-chip SRAM)** | **4 MiB per tile** (32 banks x 128 KiB, `L1mBlock = 64B`, `L1mAddrUnit = 16B`). `hasBankInterleaving() == true`, `allowBankConflict() == true`. | Bank-ID conflicts are hardware-interleaved away, but each tile's 4 MiB SM is private and bandwidth-bounded. Use runtime tiling when activations exceed practical spatial/sequence sizes (e.g., VAE/audio/long context). |
| **GM (Global DDR)** | Shared across cores; compiler estimate ~95 GB/s (1 core), ~131 GB/s total (2 cores). | Uses linear element strides aligned to 64B rules. Keep weights packed (SSFP4/8) and KV caches HMFP8 when supported to halve DDR traffic. |
| **WB / LUT** | Dedicated on-chip weight and LUT buffers. | Multi-bucket Craft bundles share one physical `weights.bin` pool (`require_shared=True`); keep bucket layouts compatible. |

## 3. Layouts, Tile-Split, and Alignment

- **SM 4-tile split layouts**: XH2 splits tensors across the 4 tiles of a core using 64B inner blocks:
  - 8-bit (`G32E8` / `si8`): `4W64C` (`w % 4`, `1x64`), `16W64C` (`(w // 4) % 4`, `4x64`), `256C` (`(c // 64) % 4`, `C=64`).
  - 16-bit (`fp16` / `si16`): `4W32C`, `16W32C`, `128C` (32 elements = 64B per tile).
- **32-bit Transpose Penalty**: 32-bit transposes are modeled at **8x lower efficiency** in `Xh2Target::getTransLayoutCycles`, and several 32-bit intra/inter/collaborative transpose paths are unsupported. Keep high-traffic activations in FP16 or packed 8-bit, and keep `ForceFP32` localized inside norms/accumulators.
- **Weight Alignment (`nshare = 64`)**:
  - `SSFPLinear`: requires **`Ci % 64 == 0`** and **`Co % 32 == 0`**.
  - Grouped `SSFPConv2d` (`groups > 1`): requires **`Ci / groups % 64 == 0`** and **`Co % 32 == 0`** (`groups=1` handles unaligned logical `Ci`/`Co` via native activation tail handling).
  - Unaligned depthwise kernels (e.g., `32 x 1 x 3 = 96` elements) fail `reshape(-1, 64)` during packing — widen to dense (`32 x 32 x 3`) or zero-pad kernel taps in `CraftWeightResolver`.

### Common Misalignment Patterns & Zero-Graph-Cost Fixes

| Symptom | Root Cause | Producer-Side Fix (Zero Graph Cost) |
|---|---|---|
| Partial RoPE (`rotary_dim < head_dim`, e.g. 96 of 128) | `RoPE` half-rotates the entire last axis (`i` with `i + d/2`) | Permute `to_q`/`to_k` weight rows via `TensorTransform` (`[rot0 \| tail0 \| rot1 \| tail1]`); feed `(S, head_dim)` `cos`/`sin` with `1`/`0` on passthrough channels |
| Depthwise conv quant failure (`size 96` etc.) | Fixed `nshare = 64` quantizer grouping | Widen to dense conv or pad kernel axis with zero taps inside `CraftWeightResolver` |
| Awkward widths (`96`, `100`, `12`, prime tails) | Partial vector masks / RVV tail rearrange on fast axis | Pad embedding/bucket/weight width at producer to a multiple of 64; publish in `config.json` |
| `chunk` / `split` / `reshape` chains | Emits extra rearrange ops | Replace with explicit static slices on an already-aligned layout, or fold split into weights |
| Per-forward RoPE trig (`arange` + outer + `cos`/`sin`) | Repeats static math on NPU every call | Bake `(max_pos, dim/2)` `cos`/`sin` tables as `DerivedConstant` at export time; keep only `Gather` |

For worked examples and measurements, see [Graph Optimization Worked Cases](../../../../docs/exporter/optimization.md#worked-cases).

## 4. Pack Formats (`G32E8`, `G32E8S11`) and Precision Contracts

- **`Pack::None`**: Normal FP16 / FP32 / INT8 / INT16 / INT32.
- **`G32E8` (SEFP8 / HMFP8)**: 32-element group sharing an 8-bit exponent embedded in packed integer bits (two 32-element half-groups form one `nshare=64` block).
  - `Linear` and `Conv2d` accept FP16 graph activations and convert to **SEFP8** (`ActivationQuantization(bits=8, fp_mode="sefp", hidden_bit=True, nshare=64)`) internally by default.
  - `pack_hmfp8(x, axis=...)` explicitly packs FP16 workspace/cache tensors into `int8` `Hmfp8Packing`: K cache packed along `head_dim` (`axis=3`), V cache packed along `seq_len` (`axis=2`).
  - **Hazard**: Because 32 elements share one exponent, **zero out invalid padded tokens before `pack_hmfp8`** (and after QK-norm/RoPE), or garbage values in padded slots will corrupt the shared exponent of valid tokens.
- **`G32E8S11` (SSFP4–8 Weights)**: Shared exponent + shared scale (`WeightQuantization(bits=4..8, fp_mode="ssfp", hidden_bit=False, nshare=64)`).
  - `quantize_ssfp_linear` produces `.mantissa` INT8 `[Ci/64, 64, Co]` and `.scale` FP16 `[Ci/64, 1, Co]`.
  - **SSFP8 pitfall**: SSFP8 `SSFPLinear` compilation with default compiler statistics requires representative `compile_weights`; if the sample triggers narrower INT4 compression, out-of-range real weights fail at export time.
- **`FlashAttention` Attribute Mapping Pitfall**: Frontend `p_bits` maps to backend `s_bits` (softmax probability **P** precision), *not* `QK^T` score precision. Always verify actual KV cache precision in `ports.json` (`inspect_kv_cache_precision`), not just config flags.
- **Static Schedule & Port ABI**:
  - `@tir.block` + `sdk_schedule` / `scf.for` reuses compiled kernel code across uniform layers.
  - External `tir.TensorSpec` program/stage ports require **`rank >= 1`** (zero-rank scalar external ports are rejected).
- **Saturating Arithmetic (`SATURATE`) & Double-Mask Semantics**:
  - Most XH2 FP16 and integer ops lower to `SATURATE` mode (clamping overflow to `±65504` rather than emitting `±Inf` or `NaN`).
  - Consequently, passing an `isfinite()` / "no `Inf`/`NaN`" check does **not** prove absence of numerical overflow — inspect saturation hits (`abs(x) >= 65504`) and compare output distributions against the reference.
  - This is also why attention visibility masks add `-65504` **twice** in saturating FP16 (`MaskedAdd` / HMCC): adding a single `-65504` to a saturated `+65504` score produces `0` instead of masking it out, whereas two saturating additions guarantee `-65504` (and why `FlashAttention` halves finite `bias` in MLIR before combining with the mask).
