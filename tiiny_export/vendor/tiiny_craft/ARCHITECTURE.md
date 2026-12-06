# tiiny_craft Architecture and Responsibilities

## Operator Declarations and Backend Separation

`ops/` defines operator signatures, argument validation, configuration dataclasses, and static graph decompositions, while `nn/` owns logical parameters and module composition (`Linear`/`SSFPLinear` in `nn/linear.py`, normalization layers in `nn/normalization.py`). Neither `ops/` nor `nn/` embeds PyTorch tensor math or raw MLIR dialect glue outside operator dispatch.

`operation(lower_*)` in `runtime/dispatch.py` binds each operator to its MLIR lowering (`backends/mlir/`), while the PyTorch reference backend explicitly registers `execute_*` functions (`backends/torch/`). Calling outside a `Session` emits MLIR; calling inside an active `Session` runs the registered PyTorch reference kernel (failing immediately if unregistered). Compile-time HMFP/SSFP/SEFP operand packing lives under `backends/mlir/`. `Session` manages device placement, execution dtype, state buffers, and lazy constant materialization without implementing operator math directly.

Constants are typed by origin: `Constant` holds literal arrays, `DerivedConstant` holds pure generation recipes, `Parameter` holds checkpoint bindings, and mutable buffers (such as KV caches) are explicit graph inputs. Derived constants record only their recipe during capture and materialize lazily on first reference execution; literals, derived constants, and weights share `WeightStore` residency and LRU memory management.

The checkpoint reader preserves source floating-point precision (representing BF16 losslessly in host FP32 buffers). Compiler materialization casts strictly to declared operand dtypes, while `Session` materialization follows `Session.dtype`. Reference `RMSNorm` computes variance and scale products in FP32 before casting back to input dtype, and attention uses standard scaled dot-product reference math. Python scalar arithmetic preserves standard scalar promotion semantics while enforcing tensor-tensor dtype and saturation rules. `validation.py` provides finiteness, cosine similarity, relative L2, and routing diagnostics.

`WeightStore(resolver)` loads raw tensors through `read_checkpoint` and computes derived constants via registered builders; `resolver.read_logical(name)` inspects transformed logical parameters directly without bypassing provenance separation.

## Reusable Capture and Reference Execution

Top-level execution graphs use `@craft.program` on `forward`, invoking `@craft.component` submodules inside static loops or DAGs. Each `@craft.component` marks an independent compilation boundary whose internal non-component submodules inline into a single compute block. `nn.ModuleList` manages ordered submodules and `checkpoint="..."` / `logical="..."` namespace overrides; explicit weight sharing is declared via `CheckpointBinding`.

`craft.define(model, hidden_spec, caches_specs, shared_specs)` inspects top-level topology to emit a `ProgramDefinition` (SDK program, merged weight registry, and port mappings) without executing component bodies, reading checkpoints, or lowering MLIR. Identical adjacent components coalesce into repeated stages while keeping distinct parameter rows and cache ports per layer. Do not mutate module structure after calling `craft.define`.

Program signatures support single chains as well as multi-input DAGs, shared-state dataclasses, per-layer state bundles, zero-copy `craft.partition` / `craft.assemble` views, named `dict[str, Tensor]` returns, and compile-time `port_names` (`tir.PortNaming`). Single-chain FP16 programs emit a minimal `_identity` port-ABI entry wrapper, while multi-input/branching graphs emit typed `Dataflow` schedules via `tir.GraphBuilder` with automatic periodic `FlowLoop` coalescing (`coalesce_loops=True`). Nested `@program` functions, unconsumed component calls, and dynamic Python tensor branching are rejected explicitly.

Reference execution runs via `session.run(model, *inputs, **state)` or directly from a cached `ProgramDefinition` (`bind_execution_inputs`), supporting both CPU bounded-LRU execution and GPU-resident CUDA execution. On CUDA, `Session(weights, device="cuda:0", dtype=torch.bfloat16)` keeps weights resident on device by default and executes indexing, slicing, KV cache updates, and attention without per-layer host synchronization (accumulating bounds checks on device until run completion). `tiiny_ir.capture_program` freezes block bytecode and logical `ConstantBinding.recipe` descriptors so `prepare(plan)` compiles inside fresh MLIR contexts without re-running model Python code.

Representative compile samples persist through `CraftCompileSamples`, hashing content before generating temporary compile inputs only on cache misses. Offline SSFP parameter caches under `cache_dir/parameters` key entries by source content, transforms, bit width, and layout rather than file path, and SDK `weights.bin.json` records `parameter_bindings` linking physical weight hashes back to logical slots.

The end-to-end compilation model compiles all static buckets first, converts real checkpoints once offline, and links multiple bucket graphs to a single shared physical `weights.bin` pool.

## Layer Responsibilities

| Layer | Responsibility |
| --- | --- |
| `craft.nn` | Module composition, logical namespaces, and scoped parameter bindings |
| `craft.ops` | Typed operator signatures, metadata checks, and static decompositions |
| `craft.backends` | Clean split between MLIR lowering/packing and PyTorch reference kernels |
| `craft.runtime` | Execution sessions, operator dispatch, lazy loading, and residency control |
| `craft.constants` | Literal arrays and reproducible derived constant recipes |
| `craft.weights` | Weight specs, registries, quantization policies, and offline quantization |
| `craft.ir` | Compatibility helpers and IR inspection utilities |
| `tiiny_ir` | Compute blocks, loops, transform plans, artifact caches, and shared packaging |
| Compiler / Linker / Runtime | Physical layout, weight transform execution, linking, and NPU execution |

All public APIs keep explicit argument/return type annotations and static sorted `__all__` exports (`ops/__init__.py` and `tiiny_craft/__init__.py`). `tiiny_craft` never modifies generated C++, manifests, streams, or constant tables after SDK compilation.

## Capture-Path Principles

Operator lowerings and attributes mirror native compiler IR definitions and frontend converter contracts directly, never introducing hidden PyTorch-compatibility workarounds that alter operator semantics:

- `LogSoftmax` emits `Softmax -> Unary(Log)` rather than a manual log-sum-exp approximation.
- Integer `abs` and `neg` emit native unary ops without adding wraparound compensation.
- Operators without a native compiler lowering fail explicitly rather than falling back silently.

## Default Quantization Policy

The baseline `QuantizationPolicy()` specifies standard mixed-precision quantization:

| Setting | Specification | Craft Representation |
| --- | --- | --- |
| Weight quantization | 4-bit / 8-bit SSFP | `WeightQuantization(bits=4)` or `WeightQuantization(bits=8)` |
| SSFP hidden bit | Disabled | `hidden_bit=False` |
| Graph activations | FP16 | `QuantizationPolicy.activation_dtype="float16"` |
| Operator inputs (Linear / Conv) | SEFP8 (`hidden_bit=True`, `nshare=64`) | `ActivationQuantization()` |
| LayerNorm precision | FP32 variance/mean and `force_fp32` | `LayerNormPolicy()` |

Graph activation dtype (FP16) and internal SEFP8 operator input conversion represent separate levels; explicit `HMFP(...)` and `precision=None` modes remain opt-in options on `MatMul`, `Gemm`, `Conv*`, and `Linear` probes without substituting for the default SSFP contract.

## Validation Notes

Two-layer and full decoder benchmarks across sequential and multimodal graphs verify multi-bucket compilation, strict cross-bucket weight sharing, continuous KV cache updates, and PyTorch/SDK reference parity checks. See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for current platform and deployment boundaries.
