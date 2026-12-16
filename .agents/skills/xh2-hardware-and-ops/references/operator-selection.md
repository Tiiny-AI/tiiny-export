# `tiiny_craft` Operator Selection and Hard Boundaries

Authoritative capability inventory: [CAPABILITIES.md](../../../../tiiny_export/vendor/tiiny_craft/CAPABILITIES.md) (261 ops, 31 `nn` modules).
Authoritative limitation list: [KNOWN_LIMITATIONS.md](../../../../tiiny_export/vendor/tiiny_craft/KNOWN_LIMITATIONS.md).
Detailed contracts: [operator-reference.md](../../../../tiiny_export/vendor/tiiny_craft/docs/operator-reference.md).

## 1. Preferred Native Operator Mapping

| Architecture Pattern | Use This `tiiny_craft` Op / Module | Key XH2 Contract & Gotchas |
|---|---|---|
| Linear projection | `nn.Linear` / `SSFPLinear` | Default W4 SSFP + SEFP8 (`A8`). `Ci % 64 == 0`, `Co % 32 == 0`. SSFP8 needs representative `compile_weights`. |
| 2D Convolution | `nn.Conv2d` / `FusedConvReLU2d` / `SSFPConv2d` | `dilation=1`. `groups=1` allows unaligned `Ci`/`Co`; `groups>1` needs `Ci/groups % 64 == 0`, `Co % 32 == 0`. Use SSFP4 default (SSFP8 Conv2d device numerics unverified). |
| 1D / 3D / Transposed Conv | `nn.Conv1d` / `Conv3d` / `ConvTranspose1d`/`2d` | **Rejects default SSFP policy** explicitly. Use `precision=None` or explicit `HMFP(...)` (or adapt 1D temporal conv to `Conv2d` `(1, K)` when SSFP is desired). |
| Causal / Sliding / Sinks / Dense Attention | `FlashAttention` | BHSD FP16, defaults `q/k/v/p_bits=8`. Causal uses internal mask from `past_seq_length`/`current_input_length`. Accepts HMFP8 K/V (`is_causal=True, sliding_window=None`). Static non-causal needs `Sk >= 512`. Separate `bias` is halved in MLIR (HMCC adds twice). |
| Static / Dual-Core DiT Attention | `static_attention` / `grouped_q_top_p_attention` | Call `preferred_static_attention_config()` from `common/craft/dynamic.py` (dual-core XH2 prefers `tiles=(512, 512), head_tile=4` with 1D `(1, 1, 1, K)` mask). |
| Generic 4D Attention | `ScaledDotProductAttention` | Static 4D `BHSD`/`BSHD`, 64-token tiles, 16-bit internal Q/K/V/S, optional `scale` on Q and additive mask. Does not mutate KV cache. |
| KV Cache Update | `KVCache` | Native append (`write_back=True`), read-only concat, sliding window (`ceil((window + new_cap - 1)/16)*16`), MTP compact-append, or HMFP8 `tir.update_kv_cache` (K axis 3, V axis 2). |
| Normalization | `nn.RMSNorm`, `AdaRMSNorm`, `nn.LayerNorm`, `GroupNorm`, `InstanceNorm*` | **Never** hand-code `ReduceMean + rsqrt + mul`. `LayerNorm` defaults `force_fp32=True`. Use `AdaRMSNorm` directly for dynamic weights. |
| Rotary Embedding | `RoPE` | Full-width half-rotation `(i, i + d/2)` on FP16. Fold partial RoPE via `TensorTransform` row permutation; bake static `cos`/`sin` tables. |
| Mixture of Experts | `MoeBlock` / `MoeBlockOss` + `nn.MoE` | Requires `H >= 256` on target device loops. SiLU bundles default `[280]` LUT; GELU and `glu_oss` require explicit offline `LUTTable` (`[280]` FP16). |
| SSM / Linear Attention / RNN | `Mamba1SelectiveScan`, `Mamba2ChunkScan`/`RecurrentScan`, `GDRChunkScan`/`RecurrentScan`/`GDRBlockTriInverse`, `GRUScan`/`LSTMScan` | Chunked/recurrent hardware scans; `GRUScan`/`LSTMScan` require explicit `sigmoid_table`/`tanh_table`. Note host interpreter state-writeback limits — validate multi-step state on ASIC. |
| Non-linearities & LUTs | `silu`, `gelu`, `Softmax`, `SinksSoftmax`, `SnakeBeta`, `LUT` / `LUTTable` | Hardware `[280]` FP16 LUT. For `SnakeBeta`, precompute `exp(alpha)` and clamp `beta_safe` to `[1/65504, 65504]` in `CraftWeightResolver`. |
| Dynamic / Static Indexing & Scatter | `DynamicSlice`, `GetItem`, `Gather`, `GatherElements`, `BatchGather`, `GatherND`, `ScatterElements`, `ScatterND` | `DynamicSlice` takes runtime `INT32` starts + static output window (`axis`, positive `stride`). Avoid `Gather`/`Scatter` whenever contiguous compile-time data + `Slice` suffices; for unavoidable large `Gather`/`Scatter`, benchmark `NPU -> host Gather/Scatter -> NPU` on XH2 ASIC. |
| Spatial Resize & Sampling | `Resize2d`, `GridSample`, `ImageResize`, `DynamicImageResize` | `Resize2d`: `nearest`/`bilinear` over rank-4 FP16 NCHW (or `[B, T, F]`). `GridSample`: 2D bilinear `zeros`/`border`. |

> **Gather / Scatter Cost Gate**: (1) First try rewriting irregular indexing into contiguous, compile-time-known data + static `Slice` / `DynamicSlice` (or `CraftWeightResolver` layout). (2) If `Gather`/`Scatter` is truly unavoidable on large tensors, benchmark on **XH2 ASIC** whether splitting the graph into `NPU compute -> host Gather/Scatter -> NPU compute` is faster than running it on NPU.

## 2. RVV-Only Operations and Implicit RVV Fallback Triggers

These operations have **no NPU macro-engine path** (or silently drop to RVV) and contend with VP lanes via `VP_RVV_LOCK`:

- **RVV-Only Operations (always run on RVV)**:
  - **Bitwise ops**: `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `bit_shift` (left/right).
  - **Logical binary ops**: `logical_and`, `logical_or`, `logical_xor`.
  - **Modulo**: `mod`.
  - **Non-finite classification**: `isnan`, `isinf` (and `NanToNum`, which builds on them).
  - **Prefix scan**: `CumSum` (RV scalar + RVV).
  - **Irregular element indexing / spatial sampling**: `GatherElements`, `ScatterND`, `GridSample`, and non-VP `FeatureResize` branches.
- **Common Implicit RVV Fallback Triggers (ops with macro paths that silently fall back to RVV)**:
  - **SM-resident broadcast binary ops**: two SM operands with `lhs.shape != rhs.shape` (especially broadcasting inside a layout block) dispatch to RVV.
  - **`FP32 <-> FP16` `Cast`**: `rtz` / `rnu` rounding modes or small casts run on RVV (only large `rne` casts take the VP command path).
  - **FP32 `Norm`/`RMSNorm`**, non-standard `Reduce` axes/types, and non-64-aligned tail elements.
- **Exporter takeaway**: Static-fold or move RVV-only ops (bit masks, index math, `isnan`/`isinf` checks, `mod`, `CumSum`) to export time or the host runtime whenever possible. If unavoidable on large tensors, measure ASIC latency and verify whether splitting around the host is faster.

## 3. Hard Unsupported / Explicit-Reject Boundaries

Never emulate unsupported modes with `Gather`, `Pad`, or RVV workarounds; fail explicitly or keep dynamic logic in the runtime:

- **Convolutions**: `Conv3d` with `groups > 1` and `kernel_depth > 1` is rejected; `Conv1d`/`3d`/`ConvTranspose*` reject default SSFP; `SSFPConv2d` requires `dilation=1`.
- **Resize & GridSample**: `Resize`/`Resize2d` reject `bicubic`, `area`, `linear`, `nearest-exact`, and `align_corners=True` on size-1 axes. `GridSample` rejects `nearest` and `reflection`. `ImageResize`/`DynamicImageResize` are YUV420/422/444-to-INT8-YUV444 (`DynamicImageResize` rejects `fmt=None`).
- **Attention**: `FlashAttention` static non-causal requires `Sk >= 512`; finite `bias` is unsupported with runtime lengths, `sparse_mode`, or `sink`. `MaskedSoftmax` does not support sliding/segmented masks (use `FlashAttention` or additive mask).
- **Reductions & TopK**: `TopK` rejects `INT8` (FP32 compiled support is partial: `stable` index-only). `Reduce` rejects integer `prod`/`mean`/`square_mean` and arbitrary FP32 reduction inputs (`argmax`/`argmin` always return `INT32`).
- **Elementwise & Non-finite**: Non-LUT `pow` supports exponents `1` and `2` only. `NanToNum` rejects `FP32`. `Pad` rejects negative padding and `wrap`. `Scatter*` rejects `multiply` reduction.
- **FP32 statistical / dynamic-quant ops**: `DotRsqrt` and `DynamicQuantizeLinear` are out of scope (never approximate in FP16).
- **Zero-rank external ports**: `rank == 0` external `tir.TensorSpec` program/stage ports are rejected by SDK specs.
