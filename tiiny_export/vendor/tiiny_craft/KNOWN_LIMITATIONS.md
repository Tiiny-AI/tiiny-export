# Known Limitations and Out-of-Scope Boundaries

This document summarizes public API boundaries, unsupported operator modes, and features that remain out of scope for `tiiny_craft`. Capabilities that do not yet have full compiler or runtime support fail explicitly rather than falling back to silent floating-point approximations.

## Quantized Attention and MoE

- **Configurable block-floating-point FlashAttention**: `ScaledDotProductAttention` and `FlashAttention` implement FP16 and 8/16-bit quantized attention paths aligned with standard compiler contracts. Separate configurable-accumulator SEFP formats (`BfpFlashAttention`) are not exposed under mock FP16 fallbacks.
- **`MoeBlock` / `MoeBlockOss`**:
  - `MoeBlock` and `MoeBlockOss` accept pre-quantized `SSFPExpertWeights` (SSFP4/SSFP8) and target hidden dimensions of at least 256 in compiled device graphs.
  - SiLU bundles a default `[280]` lookup table; GELU and OSS GLU (`glu_oss`) require an explicit offline-prepared `activation_table` (`LUTTable` or packed FP16 `[280]`).
  - Ungated MoE graphs (`nn.MoE(..., gated=False)`) lower through IR and run in Torch reference mode, while missing biases are zero-filled in SSFP execution paths.
  - Standalone metadata-only MoE compilation without sample weights, cross-bucket MoE weight sharing, and compiled deployment of custom MoE kernels remain experimental and unverified.

## SSFP Quantization and Convolutions

- **Representative compilation samples (`compile_weights`)**:
  - SSFP4 `SSFPLinear` supports weightless graph compilation without reading checkpoint files.
  - SSFP8 `SSFPLinear` compilation with default compiler statistics enabled requires a representative `compile_weights` sample matching expected shapes and value ranges. If a representative sample's value range triggers narrower INT4 weight compression, all layers sharing that compiled kernel must stay within INT4 representable range (out-of-range real weights are rejected at export time).
- **`Conv2d` / `FusedConvReLU2d`**:
  - Default SSFP `Conv2d` requires `dilation=1`; `groups=1` supports unaligned logical channels, while grouped convolutions require `Ci/groups % 64 == 0` and `Co % 32 == 0`.
  - SSFP8 `Conv2d` compiled device numerics are not verified for production deployment (use SSFP4 by default).
- **`Conv1d`, `Conv3d`, and transposed convolutions**:
  - These variants do not implement the default SSFP policy and reject it explicitly. Use explicit `precision=None` or `HMFP(...)` configurations where supported.
  - `Conv3d` with `groups > 1` and `kernel_depth > 1` is rejected explicitly.

## Resize and Spatial Sampling Modes

- **`Resize` / `Resize2d`**: Only `nearest` and `bilinear` interpolation over static rank-4 FP16 NCHW inputs (or `[B, T, F]` speech sequences) are supported. `bicubic`, `area`, `linear`, and `nearest-exact` are rejected explicitly rather than emulated via custom pooling or Gather graphs; `align_corners=True` rejects size-1 spatial axes.
- **`ImageResize` / `DynamicImageResize`**: Hardware YUV modes require explicit `yuv420`, `yuv422`, or `yuv444` formats (`DynamicImageResize` rejects `fmt=None`). RGB/R8 inputs, mean/std normalization, and non-INT8 YUV output modes are not provided.
- **`GridSample`**: Supports 2D bilinear sampling with `zeros` and `border` padding. `nearest` interpolation and `reflection` padding are rejected explicitly.

## Data Types, Numerics, and Scalar Ports

- **Static attention sinks**: `ScaledDotProductAttention` and `static_attention` do not expose sink logits; sink-aware normalization is exposed separately via `SinksSoftmax` / `SinksMaskedSoftmax`.
- **`TopK`**: Accepts FP16, FP32, and signed INT16/INT32 inputs (returning INT32 indices). INT8 inputs are rejected explicitly without widening adapters; compiled device support for FP32 scores is partial (`stable` index-only only).
- **Reductions (`Reduce`)**: Integer `reduce_prod`, integer `reduce_mean`, integer `reduce_square_mean`, and arbitrary FP32 reduction inputs are rejected to preserve compiler verifier contracts (`argmax`/`argmin` always return INT32 indices).
- **`Clip` with FP32 tensor bounds**: FP16 and INT8/16/32 tensor bounds compile for target execution, while FP32 tensor-bound graphs follow backend FP32 binary support limits and are not silently downcast to FP16.
- **FP32 statistical / dynamic quantization ops**: Precision-sensitive reductions such as FP32-variance `DotRsqrt` and `DynamicQuantizeLinear` are out of scope until full FP32 reduction/elementwise backend support is available; they are not approximated in FP16.
- **Zero-rank scheduler ports**: While `Gather` and `Embedding` handle scalar indices internally within compute blocks, external SDK `tiiny_ir.TensorSpec` program/stage ports require positive tensor ranks (`rank >= 1`).

## Stateful Operators and Framework Scope

- **Stateful cache/scan reference checks**: In-place host write-back propagation on `KVCache`, `Mamba2ChunkScan`, `Mamba1SelectiveScan`, and `GDRChunkScan` exhibits known limitations in the stateless native host interpreter; validate multi-step persistent cache updates on target runtime or Torch `Session` execution.
- **Unsupported framework/runtime constructs**: Graph-splitting tags (`XHTag`), untyped placeholder nodes (`PlaceHolderModule`), dummy buffer placement markers (`NoneParameterModule`), and unseeded runtime RNG (`RandomNormalLike`, `RandomUniformLike`) are excluded from `tiiny_craft` unless explicit SDK/runtime contracts exist.
