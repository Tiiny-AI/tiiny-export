# Operator and Usage Reference

> Detailed operator contracts, model binding examples, and packaging rules for `tiiny_craft`.
> For installation and quickstart see [README](../README.md); for capability inventory and open limits see [CAPABILITIES](../CAPABILITIES.md) and [KNOWN_LIMITATIONS](../KNOWN_LIMITATIONS.md).

## Overview and SDK Integration

Inside a repository checkout, `import tiiny_craft as craft` works directly; in standalone environments install editable with:

```bash
python -m pip install --no-deps --no-build-isolation -e tiiny_export/vendor/tiiny_craft
```

All operators import identically from `tiiny_craft` or `tiiny_craft.ops`, and parameter-owning modules import from `tiiny_craft.nn`. Operator instances store configuration only (never MLIR Contexts or `ir.Value` objects) and lower inside `tir.block` / `tir.schedule` / `tir.for_loop`.

```python
import tiiny_ir as tir
import tiiny_craft as craft

# Instances store Python configuration only and are reusable across blocks and MLIR contexts.
projection = craft.Linear(2560, 4096, precision=craft.HMFP(16, 8))
norm = craft.RMSNorm(2560, eps=1e-6)

@tir.block
def attention_projection(hidden, layer):
    hidden = norm(hidden, layer.norm_weight)
    return projection(hidden, layer.q_weight)
```

`@tir.block` registers the target dialects on the active MLIR context automatically. When constructing MLIR manually without SDK decorators, call `xh2.register_dialect(ir.Context.current)`.

### Module Interface (`nn.Model` / `nn.Module`)

Model definitions inherit from `nn.Model` (or `nn.Module`) with explicit dataclass configurations. Declare parameters during `__init__` and write pure computation with explicit type annotations in `forward`:

```python
from dataclasses import dataclass

import tiiny_ir as tir
from mlir_hmcc import ir
from tiiny_craft import HMFP, nn


@dataclass(frozen=True)
class Config:
    hidden_size: int = 64
    eps: float = 1e-6


class Projection(nn.Model):
    def __init__(self, config: Config) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.eps)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, precision=HMFP(16, 16))

    def forward(self, hidden: ir.Value) -> ir.Value:
        return self.proj(self.norm(hidden))


model = Projection(Config())
# Optional override when checkpoint keys differ from module attribute paths:
model.set_weight_names((nn.WeightName("norm.weight", "input_layernorm.weight"),))
compute = model.as_block()
program = tir.for_loop(
    compute,
    shape=(1, 64),
    capacity=2,
    steps=2,
    constants=model.layer_weights(prefix="model.layers", indices=range(2)),
)
```

- `model.weights(prefix="...")` returns a single `ParameterBundle` dataclass; `layer_weights(...)` returns a tuple ordered by `indices` without reading any checkpoint tensors. Parameterless `nn.Model.as_block()` calls produce `@tir.block` functions without an extra `constants` parameter.
- `nn.Model.forward` requires explicit positional annotations (no defaults), an explicit return annotation, and avoids reserved names (`constants`, `__craft_*`).
- `ParameterSchema` / `schema.bind(constants)` remains available for explicit scope control:

```python
model = Projection(Config())
schema = model.parameter_schema()

@tir.block
def compute(hidden: ir.Value, constants: nn.ParameterBundle) -> ir.Value:
    with schema.bind(constants):
        return model.forward(hidden)
```

Parameters are collected from public module attributes (checking nested containers/dataclasses for cycles or shared parameters). Structural edits invalidate prior schemas/blocks and fail explicitly if reused.

## Per-Layer Constants and Multi-Bucket Shared Packaging

All static buckets are compiled before converting real weights once through SDK APIs (`tir.prepare`, `tir.plan_package`, `tir.export_package`, `tir.load_package`):

1. Declare per-layer bindings via `tir.ConstantBinding` / `nn.Model.layer_weights(...)` or `nn.ModelBindings`.
2. Compile each bucket with `tir.prepare(program, compile_weights=representative_layer, cache_dir=...)`.
3. Inspect cross-bucket weight transform compatibility with `tir.plan_package`.
4. Export shared physical weights once with `tir.export_package(graphs, weights=checkpoint_reader, require_shared=True, output_dir=...)`.

Rules and guarantees:
- Strict sharing (`require_shared=True`) fails explicitly if buckets produce incompatible physical layouts; `tiiny_craft` never patches compiled binaries, manifests, streams, or constant tables post-compile.
- Keep one consistent checkpoint snapshot across an entire export run, using distinct `weights` entries per layer while sharing compiled kernel code across repeated blocks.

## Quantized Linear, Convolution, Layout, and Packing

### `Linear` and `SSFPLinear`

- **Default contract (`QuantizationPolicy()`)**: `Linear` and `nn.Linear` default to SSFP4 weights (`.mantissa` INT8 `[Ci/64, 64, Co]`, `.scale` FP16 `[Ci/64, 1, Co]`, optional `.bias` FP16 `[Co]`), FP16 graph activations, and hardware SEFP8 activation conversion (`ActivationQuantization.pack`). Pass `precision=WeightQuantization(bits=8)` or `SSFPLinear(..., bits=8)` for SSFP8; pass `precision=None` or `HMFP(act_bits, wt_bits)` explicitly for floating-point/HMFP probes.
- **`SSFPLinear(in_features, out_features, bits=4)`**: Requires `Ci % 64 == 0` and `Co % 32 == 0`; accepts arbitrary positive-rank static inputs `[..., Ci]` (adapting non-3D inputs internally for target execution). SSFP4 compiles metadata-only without reading checkpoint files, whereas SSFP8 compilation with default compiler statistics enabled requires a representative `compile_weights` sample ([KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md)).
- **`quantize_ssfp_linear(weight, bits=4)`**: Offline helper converting `[Co, Ci]` FP16/FP32 NumPy matrices into `SSFPLinearPayload(mantissa, scale, bits)` using group-64 minmax, FP16 scale rounding, and RNE mantissa quantization (mapping all-zero groups to `mantissa=0, scale=1`). Called after bucket compilation inside the export weight reader; never called at graph capture time.

### `ActivationQuantization` (SEFP8/16) and `pack_hmfp8`

- **`ActivationQuantization().pack(x, axis=-1)`**: Emits native `BfpCast` (`G32E8` format sharing exponents over 64 elements across two 32-element half-groups) on FP16 inputs whose packed axis is divisible by 64.
- **Explicit A16 operands**: `QuantizationPolicy(activations=ActivationQuantization(bits=16))` selects 16-bit G32E8 input operands for `Linear` / `Conv2d` and their `nn` modules, retaining the separately selected SSFP4–8 weights. Direct `SSFPLinear` / `SSFPConv2d` calls accept keyword-only `activation_bits=16`. The default remains eight bits. Torch reference execution uses logical floating values and does not emulate either operand conversion.
- **`pack_hmfp8(x, axis=...)`**: Explicitly packs FP16 workspace tensors into G32E8 `int8` storage matching `tir.TensorSpec(shape, "int8", packing=tir.Hmfp8Packing(axis=...))`. Call after QK normalization, RoPE, and zeroing invalid padded tokens so trailing garbage does not skew shared group exponents.

### `preserve_layout`

`preserve_layout(x, layout=None)` inserts a layout-barrier pseudo op blocking layout permutation across an edge inside a compute block. Leaving `layout=None` lets the compiler choose a matching physical layout automatically; passing e.g. `layout="4W32C"` constrains both sides to that physical layout.

### Convolution (`Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`, `FusedConvReLU2d`, `SSFPConv2d`)

- **Default SSFP `Conv2d` / `FusedConvReLU2d`**: Accept `SSFPConv2dWeights(mantissa, scale, bias)` with logical INT8 mantissas `[Kh * Kw * ceil((Ci / groups) / 64), 64, Co]`, FP16 scales `[..., 1, Co]`, and optional FP16 `[Co]` bias, reusing native scale splitting and `BfpPack` (`G32E8S11`). Requires `dilation=1`; `groups=1` supports arbitrary logical `Ci`/`Co` alignment (tail handling inside native activation cast without graph-level alignment padding), while grouped convolutions require `Ci/groups % 64 == 0` and `Co % 32 == 0`. Note: SSFP8 `Conv2d` compiled device numerics remain unverified for production deployment.
- **`quantize_ssfp_conv2d(weight, bits=...)`**: Offline OIHW converter reusing group-64 minmax/FP16-scale/RNE logic with offline channel padding while preserving output channels.
- **`Conv1d` / `Conv3d` / `ConvTranspose1d` / `ConvTranspose2d`**: Reject the default SSFP policy explicitly; require explicit `precision=None` or `HMFP(...)`. `Conv1d` and `Conv3d` lower through `Conv2d` (`Conv3d` uses depth-major folding and rejects `groups > 1` with `kernel_depth > 1`). All spatial/layout variants accept unbatched (`[C, ...]` / `[..., C]`) or batched FP16 tensors.
- **`is_depthwise_multiplier_1_conv1d(module)`**: Classifies `craft.Conv1d` and `nn.Conv1d` where `groups == in_channels == out_channels`.

### Floating-Point / Explicit `HMFP` Probes

- `precision=None` delegates precision selection to compiler policy; `HMFP(activation_bits, weight_bits)` inserts explicit G32E8 `BfpCast` conversions (8 or 16 bits) requiring the packed reduction/channel axis to be divisible by 64.

## Matrix Multiplication, GEMM, Embedding, and Einsum

- **`MatMul` / `matmul`**: Rank >= 2 FP16 inputs with static batch broadcasting and optional `transpose_a`/`transpose_b`. Default `precision=None` emits native `bfp=G32E8`; explicit `HMFP` supports optional `double_quant=True` (emitting non-saturating residual term accumulation). **`MatMulSEFP`** exposes explicit SEFP activation/weight matmul.
- **`GroupMatMul` / `group_matmul`**: Fixes grouping on axis `-3` (`A[-3] == groups * B[-3]` for `groups > 1`, ordinary MatMul for `groups=1`), supporting leading batch broadcasts and `double_quant`.
- **`Gemm` / `gemm`**: Rank-2 `alpha * (op(A) @ op(B)) + beta * C` (`abs(beta) <= 1e-5` omits C; `abs(alpha - 1) <= 1e-5` / `abs(beta - 1) <= 1e-5` omit unit multiplies) with non-saturating scaling/bias adds.
- **`Embedding` / `nn.Embedding`**: Wraps native `Gather` over FP16 `[num_embeddings, embedding_dim]` weight tables and static non-empty scalar or tensor INT32 indices without host weight reads, runtime bounds checks, negative wraparound, or `max_norm`.
- **`Einsum` / `einsum`**: Static direct decomposition supporting FP16 unary/binary/multi-operand equations (`opt_einsum` auto contraction ordering), ellipses, repeated indices / diagonals via static `Gather`, broadcasting, internal zero-D scalar inputs/outputs (note external zero-D program ports are rejected by SDK specs), and explicit `HMFP` precision (requiring contracted axes aligned to 64).

## Attention, RoPE, Softmax, Masks, and KV Cache

- **`ScaledDotProductAttention`**: Native attention op with 280-entry Softmax exp LUT, static 64-token Q/KV tiles, `BHSD`/`BSHD` layouts, MHA/GQA/MQA, 16-bit internal Q/K/V/S configuration, optional `scale` (`1/sqrt(head_dim)` applied to Q before masking), and optional FP16 additive masks broadcastable to `[B, Hq, Sq, Sk]`.
- **`static_attention`**: Wraps `tir.static_attention` with `valid_kv_length`, `valid_q_length`, `tiles=(512, 1024)`, `prescaled`, `head_tile` (`None | 1 | 2 | 4`), and explicit Softmax exp LUT. Dense MHA/GQA/MQA need no cache: `Hq % Hkv == 0`, and contiguous query-head groups share a KV head. Scheduled GQA branches share the original K/V operands; explicit head tiles must fit each branch after sharding. Torch execution enables the same GQA mapping. Sparse grouped-Q routing still requires equal Q/K/V head counts.
- **`grouped_q_top_p_attention`**: Wraps `tir.grouped_q_top_p_attention` passing optional `q_mean`, `k_mean`, or group `scores`, plus optional SI32 `[1]` `valid_prefix_kv_length` and `valid_prefix_q_length` prefix skips (`[0, prefix_length]`). Supports head-axis contiguous `Slice` over G32E8 HMFP8 packed K/V.
- **`FlashAttention`**: Native dense path (FP16 BHSD, `q/k/v/p_bits` in `{8, 16}` defaulting to 8): static non-causal requires `Sk >= 512`; dynamic mode requires both INT32 `[1]` lengths (`batch=1`, `head_dim % 64 == 0`), positive sliding windows with `ceil((window + Sq - 1)/16)*16` capacity, or non-causal `full_valid_kv` with pre-packed G32E8 K/V.
  Static dense calls can pass finite relative-position scores as `bias=...`, separately from the `mask=...` visibility mask. Both broadcast to `[B,Hq,Sq,Sk]`. Torch adds the original bias once; MLIR supplies `mask + bias / 2` to compensate for HMCC's two saturating mask additions. The visibility mask and logical checkpoint weights are unchanged. Finite bias is currently unsupported with runtime lengths, sparse attention, or sinks.
- **`RoPE`**: Full-width half-rotation `x * cos + concat(-x2, x1) * sin` over rank >= 2 FP16 inputs and matching broadcastable `cos`/`sin`.
- **`KVCache`**: Supports static FP16 append (`write_back=True`), read-only concat (`write_back=False`, BHSD `axis=2`), sliding window (`max_attention_length`, aligned output capacity `ceil((window + new_cap - 1)/16)*16`), MTP compact-append (`accepted_count`), and HMFP8 packed in-place cache updates (`tir.update_kv_cache` for single-batch `axis=2`, packed K on `axis=3`, V on `axis=2`).
- **`Softmax`, `LogSoftmax`, `MaskedSoftmax`, `SinksMaskedSoftmax`, `SinksSoftmax`**: Share hardware FP16 `[280]` exponential tables and `saturate=False` defaults; `LogSoftmax` emits `Softmax -> Unary(Log)`; `MaskedSoftmax`/`SinksMaskedSoftmax` take signed INT8/16/32 `[1]` or Python int `old_cache_length`; `SinksSoftmax` accepts native broadcastable sink logits.
- **`MaskedAdd`, `TriuMask` / `triu_mask` / `causal_mask`**: `MaskedAdd` emits saturated additive masking; `TriuMask` produces `key > query + valid_length` causal masks per batch entry.

## Mixture of Experts

- **`MoeBlock(H, I, E, k, ...)` & `nn.MoE`**: Lower to single native MoE ops consuming FP16 `[B, T, H]`, `[B, T, E]` routing scores, optional INT32 `[B, T, k]` external indices, and pre-quantized `SSFPExpertWeights` (SSFP4–8). Supports gated (`gate`/`up`/`down`) and ungated (`gated=False` in IR lowering) FFN forms, SiLU (bundled default LUT), or explicit offline `LUTTable`/FP16 `[280]` `activation_table` for GELU/OSS GLU.
- **`MoeBlockOss`**: Accepts `[B, T, H]`, `[B*T, k]` indices, and full `[B*T, E]` routing probabilities (no routing normalization), positive `limit` clamping (`gate` upper-clamped, `up` clamped to `[-limit, limit]` + 1), and explicit activation LUT.
- **Boundary**: Requires `H >= 256` on target device loops; compiled MoE deployment and metadata-only / shared-weight packaging remain experimental ([KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md)).

## State-Space and Recurrent Scans

- **`Mamba1SelectiveScan`**: Fused per-chunk selective scan readout (`chunk_size` 1..64, forward/reverse, preserves tail chunks without padding) returning `(output, final_state)` with dedicated exp LUT.
- **`Mamba2ChunkScan` & `Mamba2RecurrentScan`**: `Mamba2ChunkScan` emits `gdr_chunk_scan(delta_rule=False)` returning chunk attention (`state_is_cache=True`); `Mamba2RecurrentScan` implements single-token `S' = exp(g) * S + K^T * V`, `y = sum(S' * Q^T, Dk)` returning `(output, final_state)`.
- **`GDRChunkScan`, `GDRRecurrentScan`, `GDRBlockTriInverse`**: Wrap native `gdr_chunk_scan(delta_rule=True)`, `gdr_recurrent_scan_state` (single-token log-decay delta update returning updated `state`), and block lower-triangular solve (`1..64` chunk size, `2**neumann_series_length_exp` Neumann blocks).
- **`GRUScan` & `LSTMScan`**: Chunked static time unrolling with transposed weights, optional bidirectional direction batching (`batch_directions=1`, stacking `[2, B, T, I]` via static `Gather`), G32E8 MatMuls, non-saturating adds, and mandatory caller-supplied `sigmoid_table`/`tanh_table`.
- **`CumSum` / `cumsum`**: Native FP16/FP32/INT8/16/32 prefix sum with explicit `dim`, `exclusive`, `reverse`, and `saturate=True` defaults (integers wrap modulo bit width).

## Normalization, Activations, and Lookup Tables

- **Normalization**: `RMSNorm`, `AdaRMSNorm` (dynamic vector weights without unit-norm + Mul workarounds), `LayerNorm` (`force_fp32=True` default), `LayerNormChannelFirst` (NCL/NCHW), `GroupNorm` (`force_fp32=False` default), `InstanceNorm` / `InstanceNorm1d` / `InstanceNorm2d`, and L1/L2 vector `Normalization` (`sum_dtype`, `eps >= 1/65504` when FP32 sum + FP16 reciprocal applies). `BatchNorm` implements inference `sub -> sqrt/div -> mul -> add` in FP16. All Norm wrappers expose keyword-only `saturate=False` consistently.
- **Unary & Parametric Activations**: Native FP16 unary ops (`abs`, `acos`, `acosh`, `asin`, `asinh`, `atan`, `atanh`, `ceil`, `clip`, `cos`, `cosh`, `elu`, `erf`, `exp`, `floor`, `gelu`, `hardsigmoid`, `hardswish`, `leaky_relu`, `log`, `mish`, `neg`, `pow` [1 or 2 only], `reciprocal`, `relu`, `round` [native ties-away-from-zero], `rsqrt`, `selu` [`alpha=1.67326`, `gamma=1.0507` defaults], `sigmoid`, `sign`, `silu`, `sin`, `sinh`, `softplus`, `softsign`, `sqrt`, `tan`, `tanh`), integer `abs`/`neg`/`relu`/`sign` (INT8/16/32 with native saturation semantics), `Celu` (positive and negative `alpha`), `ThresholdedRelu` (`x < alpha -> 0`), `Shrink`, `PReLU` (broadcast + PyTorch axis-1 `nn.PReLU`), `InverseSigmoid` (explicit LUT), and `SnakeBeta` (`x + sin(alpha * x)^2 / (beta + eps)` using period reduction + shared `sin^2(pi*u)` FP16 `[280]` LUT).
- **Non-Finite Ops**: `IsNaN`, `IsInf` (`detect_positive`/`detect_negative`), and `NanToNum` (FP16 and integer pass-through; rejects FP32 due to native Unary constraint) emit INT8 `0/1` masks usable by `Where` and apply replacements in `NaN -> +Inf -> -Inf` order.
- **Explicit `LUT` / `LUTTable`**: `LUTTable(values, cut_points, scales)` packs FP16 `[259]`, `[11]`, `[10]` tables into native `[280]` operands (`load_table=True`, `lut_table_mask=1`).

## Arithmetic, Bitwise, Logical, Comparison, Reduction, and Aggregation

- **Binary (`add`, `sub`, `mul`, `div`, `mod`)**: Static trailing-axis broadcast (`broadcast=False` enforces exact shape), strict dtype equality with Python `int`/`float` scalar constants, FP16/INT8/INT16 `saturate=True` defaults (except INT `Div`), INT32/FP32 non-saturating, zero-truncating integer division, and C-style truncating integer `mod`.
- **Integer Bitwise & FloorDiv**: Unsigned INT8/16/32 logical `BitShift`, signed INT8/16/32 `bitwise_and`/`or`/`xor`/`not`, and signed-integer `FloorDiv` (truncating quotient corrected when signs differ and remainder is nonzero).
- **Comparison & Logical**: `equal`/`not_equal`/`less`/`less_equal`/`greater`/`greater_equal` and `logical_and`/`or`/`xor`/`not` produce INT8 `0/1` truth masks directly consumable by `Where`.
- **Reduction & Aggregation**: `Reduce` (`sum`, `mean`, `max`, `min`, `prod`, `square_mean`, `argmax`, `argmin`, `reduce_l1`, `reduce_l2`) with `saturate=True` default, explicit signed INT8/16/32 `max`/`min`/`argmax`/`argmin` (fixed INT32 indices) and non-narrowing integer `sum`, and `TopK` (`stable`/`xh2_vp`, rejects INT8). Elementwise sequence aggregations (`Sum`, `Mean`, `Max`, `Min`, `Addcmul`) operate across explicit `Sequence[ir.Value]`.

## Shape, Rearrangement, Indexing, Scatter, Padding, Pooling, and Resize

- **Static Creation & Metadata**: `Constant`/`constant` (NumPy FP16/FP32/signed INT8/16/32 literals including 0D scalars, or SDK `Weight` refs), `Arange`, `full`, `Shape`, `Size`, `DType`, `Type_as`, `OnesLike`, and `ZerosLike` (compact MLIR `DenseElements` splats; no runtime `Shape` kernels).
- **Casts**: `Cast` / `cast` / `Type_as` default floating-to-signed-integer casts to `round_mode="rtz"` (`"rne"` available explicitly; `"rnu"` restricted to FP32->FP16).
- **Shape & Spatial Rearrangements**: `Reshape` (explicit positive shapes), `Transpose` (full axis permutation), `Flatten`, `Squeeze`, `Unsqueeze`, `DepthToSpace` / `SpaceToDepth` (NCHW `DCR` and `CRD`), `Tile`, `Repeat`, `RepeatInterleave`, `Chunk`, `Unbind`, `Concat`, `Slice` / `slice_tensor`, `Roll`, `Expand`, `Stack`.
- **Indexing, Scatter & OneHot**: `GetItem` (integer/slice/`Ellipsis`/`None`/static list/static boolean list/INT32 tensor indexing using native `Slice`/`Gather`/`GatherND`), `Gather`, `DynamicSlice` (positive integer strides, runtime INT32 `starts`), `BatchGather` (`axis=1`), `GatherElements`, `GatherND`, `IndexAdd`, `ScatterElements`, `ScatterND` (`none`/`add` with native `[-axis_size, axis_size)` negative index support), and `OneHot` (INT32 indices with `[-num_classes, num_classes)` semantics).
- **Padding & Pooling**: `Pad` (`constant`, `reflect`, `edge`/`replicate`, non-negative `circular`; rejects negative pads and `wrap`), `AvgPool1d`/`MaxPool1d`, `AvgPool2d`/`MaxPool2d` (`dilation=1` for MaxPool), `AdaptiveAvgPool2d`/`AdaptiveMaxPool2d` (divisible windows and retained `None` dims across CHW/NCHW), `GlobalAveragePool`, `GlobalMaxPool`.
- **Resize & GridSample**: `Resize` / `Resize2d` (`nearest`/`bilinear` over FP16 NCHW or `[B, T, F]`; rejects `area`, `linear`, `nearest-exact`, `bicubic`), `ImageResize` (YUV420/422/444 dual-plane UINT8 -> INT8 planar YUV444, or `fmt=None` FP16 NCHW), `DynamicImageResize` (YUV dual-plane + `crop_info` `[10]`/`[1,10]`/`[2,10]` outputting INT8 planar YUV444), and `GridSample` (2D bilinear `zeros`/`border`; rejects `nearest` and `reflection`).

## Reference Execution

- `Session` executes graph logic on CPU or CUDA (`float32`/`bfloat16`/`float16`) to verify topologies, parameter scopes, cache semantics, and shape/dtype contracts without simulating hardware quantization rounding.
- Verify changes with `pytest tests/test_tiiny_craft*.py -q` and `python -m tiiny_craft.examples.*`.
