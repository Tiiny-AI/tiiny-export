# craft Native Capabilities

Authoritative inventory of the static `__all__` exports in `tiiny_craft/ops/__init__.py` and `tiiny_craft/nn/__init__.py`. This surface tracks only `tiiny_craft`'s own public API. Direct IR construction is a first-class workflow; operations without a valid backend lowering do not retain no-op stub aliases and are composed explicitly from supported primitives when needed.

Counts: **261** public operators and **31** parameter-owning modules and helpers, grouped by defining module. Read-only re-exports of operators inside `nn` are omitted from the module table to avoid double counting.

## Operators

| Module | Public Symbols | Scope / Boundary |
|---|---|---|
| `ops/activation.py` | abs, acos, acosh, asin, asinh, atan, atanh, ceil, clip, cos, cosh, elu, erf, exp, floor, gelu, hardsigmoid, hardswish, leaky_relu, log, mish, neg, pow, reciprocal, relu, round, rsqrt, selu, sigmoid, sign, silu, sin, sinh, softplus, softsign, sqrt, tan, tanh | Native nonlinear operations with explicit integer edge semantics; non-LUT `pow` supports exponents 1 and 2 only |
| `ops/aggregate.py` | Addcmul, Max, Mean, Min, Sum, addcmul, max_tensors, mean_tensors, min_tensors, sum_tensors | Elementwise aggregation across an explicit tensor sequence, not reduction axes |
| `ops/attention.py` | ScaledDotProductAttention | Static 4D scaled dot-product attention preserving native attention ops; does not mutate KV cache |
| `ops/attention_aux.py` | MaskedAdd, SinksSoftmax, masked_add, sinks_softmax | Additive attention masking and softmax with auxiliary sink logits |
| `ops/binary.py` | add, div, maximum, minimum, mod, mul, sub | Elementwise arithmetic with automatic static tail broadcasting and no implicit dtype promotion |
| `ops/causal_mask.py` | TriuMask, causal_mask, triu_mask | Causal additive/boolean masks from per-batch history lengths |
| `ops/comparison.py` | equal, greater, greater_equal, less, less_equal, not_equal | Elementwise comparisons producing INT8 truth masks usable by `Where` |
| `ops/constant.py` | Constant, constant | Explicit graph literals and SDK-owned external constant references |
| `ops/conv.py` | Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, FusedConvReLU2d | Static convolution lowering; tensor transforms express convolution semantics only; rejects `Conv3d` with `groups > 1` and `kernel_depth > 1` |
| `ops/creation.py` | Arange, arange, full | Compact static splat constants independent of checkpoint binding; runtime shapes rejected |
| `ops/dynamic_image_resize.py` | DynamicImageResize | Dynamic crop/resize with static output storage and explicit Y/UV planes + `crop_info`; rejects `fmt=None` |
| `ops/dynamic_slice.py` | DynamicSlice, dynamic_slice | Runtime INT32 `starts` with static output lengths, axes, and positive integer strides; rejects non-positive strides |
| `ops/einsum.py` | Einsum, einsum | Static Einstein summations decomposed directly without an ONNX graph |
| `ops/embedding.py` | Embedding | Inference embedding lookup backed by externally owned checkpoint weights |
| `ops/flash_attention.py` | FlashAttention | Dense FlashAttention matching hardware operand contracts; static path requires `Sk >= 512` |
| `ops/gdr.py` | GDRChunkScan, GDRRecurrentScan | Native Gated Delta Rule chunk/single-token state updates |
| `ops/gemm.py` | Gemm, gemm | Rank-2 GEMM with explicit alpha/beta scaling and unidirectional bias broadcasting |
| `ops/getitem.py` | GetItem, getitem | Static slice/list/boolean and INT32 tensor indexing without host tensor reads |
| `ops/grid_sample.py` | GridSample, grid_sample | 2D bilinear NCHW grid sampling via channel-last native op; rejects `nearest` and `reflection` padding |
| `ops/image_resize.py` | ImageResize | Image resize with explicit Y/UV ABI for hardware YUV pipelines (`yuv420`/`yuv422`/`yuv444`); RGB/R8 not provided |
| `ops/indexing.py` | BatchGather, GatherElements, GatherND, batch_gather, gather_elements, gather_nd | Native gathers with static shape validation and runtime INT32 indices; `BatchGather` fixes `axis=1` |
| `ops/integer.py` | BitShift, BitwiseAnd, BitwiseNot, FloorDiv, bit_shift, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, floor_divide | Unsigned logical `BitShift` and signed-integer bitwise/floor-division operations |
| `ops/kv_cache.py` | KVCache | Native KV cache append, sliding-window, MTP compact-append, and HMFP8 in-place updates |
| `ops/layout.py` | preserve_layout | Physical layout preservation constraint on intra-block intermediate tensors |
| `ops/linear.py` | Linear | SSFP-default projection with explicit floating/HMFP probe policies |
| `ops/logical.py` | logical_and, logical_not, logical_or, logical_xor | Native logical binary operations with explicit truth-mask conversion |
| `ops/lut.py` | LUT, LUTTable | Native lookup tables with explicit source-ordered or packed `[280]` FP16 operands |
| `ops/mamba.py` | Mamba2ChunkScan, Mamba2RecurrentScan | Mamba2 SSD chunk/single-token scan with explicit or cached state |
| `ops/mamba1.py` | Mamba1SelectiveScan | Mamba1 selective scan with native fused per-chunk recurrence/readout in FP16 |
| `ops/masked_softmax.py` | MaskedSoftmax, SinksMaskedSoftmax, masked_softmax | Native causal softmax driven by shared history length (sliding/segmented masks unsupported here) |
| `ops/matmul.py` | GroupMatMul, MatMul, MatMulSEFP, group_matmul, matmul, matmul_sefp | Matrix multiplication with static batch broadcasting; `GroupMatMul` fixes grouping on axis `-3` |
| `ops/metadata.py` | DType, OnesLike, Shape, Size, Type_as, ZerosLike, dtype, ones_like, shape, size, type_as, zeros_like | Compile-time metadata queries and shape-only splat construction (emits no runtime Shape kernel) |
| `ops/moe.py` | MoeBlock, MoeBlockOss | Native MoE routing/expert-loop lowering with explicit SSFP expert weights |
| `ops/nonfinite.py` | IsInf, IsNaN, NanToNum, isinf, isnan, nan_to_num | Floating-point classification and non-arithmetic replacement matching frontend sequencing |
| `ops/normalization.py` | AdaRMSNorm, BatchNorm, GroupNorm, InstanceNorm, InstanceNorm1d, InstanceNorm2d, LayerNorm, LayerNormChannelFirst, Normalization, RMSNorm | Logical normalization operators with PyTorch weight layouts and explicit external weights |
| `ops/one_hot.py` | OneHot, one_hot | Static one-hot encoding from runtime INT32 indices and static class count |
| `ops/packing.py` | pack_hmfp8 | Explicit G32E8 HMFP8 activation packing at graph/workspace boundaries |
| `ops/padding.py` | Pad, pad | Model-semantic static padding (`constant`/`reflect`/`edge`/non-negative `circular`); rejects negative padding and `wrap` |
| `ops/parametric.py` | Celu, InverseSigmoid, PReLU, Shrink, ThresholdedRelu, celu, inverse_sigmoid, prelu, shrink, thresholded_relu | Parameterized activations with explicit tensor slopes and static scalar attributes |
| `ops/pooling.py` | AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool2d, GlobalAveragePool, GlobalMaxPool, MaxPool2d | Static channel-first 2D pooling and adaptive/global pooling; rejects non-divisible adaptive windows |
| `ops/pooling1d.py` | AvgPool1d, MaxPool1d | 1D pooling via singleton trailing spatial axis adaptation |
| `ops/rearrange.py` | DepthToSpace, Flatten, Reshape, Roll, SpaceToDepth, Squeeze, Transpose, Unsqueeze, flatten, roll, squeeze, unsqueeze | Static shape and NCHW spatial rearrangements via native tensor operations |
| `ops/reduction.py` | Reduce, argmax, argmin, reduce_l1, reduce_l2, reduce_max, reduce_mean, reduce_min, reduce_prod, reduce_square_mean, reduce_sum | Native reductions with explicit axes, dtype, and output shape contracts; FP32 input support governed by compiler checks |
| `ops/resize.py` | Resize, Resize2d | Feature-map resize (`nearest`/`bilinear`); rejects `area`, `linear`, `bicubic`, and `nearest-exact` |
| `ops/rnn.py` | GRUScan, LSTMScan | Static recurrent scans using transposed gate weights and explicit LUT operands |
| `ops/rope.py` | RoPE | Full-width half-rotation RoPE with caller-provided positional `cos`/`sin` embeddings |
| `ops/scan.py` | CumSum, cumsum | Native prefix reductions with explicit direction, exclusivity, and saturation; integers wrap on overflow |
| `ops/scatter.py` | IndexAdd, ScatterElements, ScatterND, index_add, scatter_elements, scatter_nd | Native scatter updates (`none`/`add`) with runtime INT32 indices; rejects `multiply` reduction |
| `ops/shape.py` | Chunk, Expand, Repeat, RepeatInterleave, Split, Stack, Tile, Unbind, chunk, expand, repeat, repeat_interleave, split, stack, tile, unbind | Static expansion, stacking, and splitting without implicit alignment padding |
| `ops/snake_beta.py` | SnakeBeta, snake_beta | `x + sin(alpha * x)^2 / (beta + eps)` using explicit effective alpha/beta tensors and backend-owned LUT approximation |
| `ops/softmax.py` | LogSoftmax, Softmax, log_softmax, softmax | Native static softmax using hardware exponential LUT format |
| `ops/ssfp_conv.py` | SSFPConv2d | SSFP Conv2d reusing native scale-split and `BfpPack` weight transforms |
| `ops/ssfp_linear.py` | SSFPLinear | SSFP checkpoint projection using native compiler `WeightTransform` and low-bit pack annotations |
| `ops/static_attention.py` | grouped_q_top_p_attention, static_attention | SDK-scheduled static attention and grouped-Q top-p sparse attention |
| `ops/tensor.py` | Cast, Concat, Gather, Slice, Where, cast, concat, gather, slice_tensor, where | Core static tensor assembly, indexing, selection, and rounding-explicit casts |
| `ops/topk.py` | TopK, topk | Native TopK (`stable`/`xh2_vp`) with FP16/INT16/INT32 support; rejects INT8; FP32 device support partial |
| `ops/tri_inverse.py` | GDRBlockTriInverse | Native block lower-triangular solve (`SolveTrilOp`) for Gated Delta Rule attention |

## Parameter Modules and Helpers

| Module | Public Names | Scope / Boundary |
|---|---|---|
| `nn/activation.py` | PReLU | Checkpoint-backed channelwise activation slope parameters |
| `nn/bindings.py` | ModelBindings | Collects explicit parameter bindings and adapts them to native SDK stages |
| `nn/containers.py` | ModuleList | Ordered, named submodule container without eager weight materialization |
| `nn/convolution.py` | Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, FusedConvReLU2d, is_depthwise_multiplier_1_conv1d | Convolution modules declaring checkpoint layouts without loading weights |
| `nn/embedding.py` | Embedding | Parameter-owning embedding module delegating table storage to SDK capture |
| `nn/linear.py` | Linear, SSFPLinear | Parameter-owning projection modules wrapping the explicit craft operators |
| `nn/model.py` | Model | Compatibility base class for parameter-owning modules with explicit block adapters |
| `nn/module.py` | Module | Module composition, deterministic parameter naming, and schema binding |
| `nn/moe.py` | MoE | Logical MoE expert parameter container (`gate`/`up`/`down` or `up`/`down`) |
| `nn/normalization.py` | BatchNorm, GroupNorm, InstanceNorm, InstanceNorm1d, InstanceNorm2d, LayerNorm, LayerNormChannelFirst, RMSNorm | Parameter-owning normalization modules with PyTorch parameter layouts |
| `nn/parameters.py` | NamedParameter, OperandLayout, Parameter, ParameterBundle, ParameterQuantization, ParameterSchema, WeightName | Logical parameter slots and scoped binding to SDK-owned constant values |

## Maintenance Conventions

- Any newly exposed capability must be listed in `tiiny_craft/ops/__init__.py` or `tiiny_craft/nn/__init__.py` (`__all__`) and documented in this file under the matching category.
- When removing an operator or module, remove its `__all__` export, tests, and documentation together; do not keep unlowerable stub aliases.
- Operators without a native compiler lowering fail explicitly at entry and list their scope in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) or [docs/operator-reference.md](docs/operator-reference.md).
