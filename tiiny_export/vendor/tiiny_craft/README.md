# tiiny_craft

`tiiny_craft` is a lightweight Python operator and model-declaration layer built on top of `tiiny_ir` (used by `tiiny-export` for native NPU graph construction). It builds typed static compute blocks and dataflow schedules, compiles multiple shape buckets ahead of time without loading full checkpoints, and exports offline-quantized shared weight packages via the SDK.

## Documentation

| Document | Contents |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | Layer responsibilities, weight lifecycle, capture semantics, and default quantization policy |
| [Native Capabilities](CAPABILITIES.md) | Complete public operator and parameter-module inventory with supported scopes |
| [Operator Reference](docs/operator-reference.md) | Detailed per-operator contracts, module binding patterns, and multi-bucket packaging |
| [Known Limitations](KNOWN_LIMITATIONS.md) | Supported boundaries, rejected modes, and out-of-scope features |

## Module Layout

```text
tiiny_craft/
├── nn/             # Parameter-owning modules, containers, and scoped parameter binding
├── ops/            # Logical operator signatures, validation, and static decompositions
├── backends/mlir/  # Native MLIR lowering and quantized operand packing
├── backends/torch/ # PyTorch reference execution backend (Session mode)
├── runtime/        # Dispatch, Session lifecycle, lazy materialization, and residency policies
├── constants.py    # Literal and derived constant declarations
├── weights/        # Weight specifications, quantization policies, registries, and offline quantizers
├── ir/             # Compatibility helpers and IR inspection utilities
└── examples/       # Runnable graph-construction and multi-bucket packaging examples
docs/               # Per-operator API contracts and usage reference
```

Operators can be imported directly from `tiiny_craft` or `tiiny_craft.ops` (both export identical objects), while parameter-owning modules live in `tiiny_craft.nn`. Compilation, scheduling, caching, physical weight layout transforms, and shared package export are handled by `tiiny_ir`.

Operators dispatch automatically to MLIR lowering (`backends/mlir/`) during graph capture or to PyTorch reference kernels (`backends/torch/`) inside an active `Session`. Checkpoint floating-point precision is preserved until materialization, and `RMSNorm` always computes statistics and scaling in FP32 before casting back to the input dtype.

## Installation

Requires a matching SDK runtime/compiler environment (`mlir_hmcc` and `tiiny_ir`). Core Python runtime dependencies are `numpy` and `opt-einsum`; PyTorch and ONNX are not imported during graph capture.

Install editable from the repository root:

```bash
python -m pip install -e tiiny_export/vendor/tiiny_craft
```

Or from this package directory:

```bash
python -m pip install -e .
```

## Quickstart

Declare submodules and logical parameters in `__init__`, and express computation in `forward` using explicit type annotations:

```python
import tiiny_ir as tir
from mlir_hmcc import ir
from tiiny_craft import nn


class Projection(nn.Model):
    def __init__(self, hidden_size: int) -> None:
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden: ir.Value) -> ir.Value:
        return self.proj(self.norm(hidden))


model = Projection(64)
program = tir.for_loop(
    model.as_block(),
    shape=(1, 64),
    capacity=2,
    steps=2,
    constants=model.layer_weights(prefix="model.layers", indices=range(2)),
)
```

This declares two layers without reading checkpoint tensors. By default, `nn.Linear` binds `proj.mantissa` and `proj.scale`, and `nn.RMSNorm` binds `norm.weight`. Use `model.set_checkpoint_bindings({...})` with `CheckpointBinding(source, transforms=(...))` when checkpoint key names or tensor layouts differ from module attribute paths.

### Multi-Layer Schedules and Component Bindings

`nn.ModelBindings` decouples parameter declarations from top-level schedule control flow by returning native SDK `Stage` objects:

```python
bindings = nn.ModelBindings()
decoder = bindings.bind_model(Projection(64), prefix="model.layers", indices=range(2))


@tir.schedule(inputs=(tir.TensorSpec((1, 64)),))
def program(hidden):
    for index in range(2):
        hidden = decoder(hidden)
    return hidden


registry = bindings.finish()
```

Pass runtime mutable/shared state via `layer_ports` and `shared_ports`. When merging registries across shape buckets with `BindingRegistry.merge(...)`, overlapping slot names must match on logical specs, checkpoint provenance, quantization rules, and structured constant builder keys.

## Compilation and Shared Weight Export

Compile all static shape buckets first using representative compile-time specs or sample readers, then export a single shared physical weight pool offline from the real checkpoint:

```python
graph = tir.prepare(program, compile_weights=representative_layer, cache_dir=cache_dir)
package = tir.export_package(graphs=(graph,), weights=checkpoint_reader, output_dir=output_dir)
```

Floating-point weights can be quantized offline into logical mantissa/scale payloads using `quantize_ssfp_linear` and `quantize_ssfp_conv2d`, leaving physical layout formatting and deduplication to `tir.export_package`. See [Per-Layer Constants and Multi-Bucket Shared Packaging](docs/operator-reference.md#per-layer-constants-and-multi-bucket-shared-packaging) for complete details.

## Default Quantization Policy

- **Linear / Conv2d**: Default SSFP4 weights (SSFP8 supported where explicitly exposed), FP16 graph activations, and hardware SEFP8 inputs (`ActivationQuantization`). Explicit `QuantizationPolicy(activations=ActivationQuantization(bits=16))` selects A16 operands while preserving the weight policy.
- **Module ABI**: Default `nn.Linear` and `nn.Conv2d` bind `.mantissa`, `.scale`, and optional `.bias` without reading raw checkpoints during capture.
- **Conv2d constraints**: Default SSFP requires `dilation=1`; `groups=1` accepts unaligned logical channels, while grouped convolutions require `Ci/groups % 64 == 0` and `Co % 32 == 0`. Other Conv families (`Conv1d`, `Conv3d`, transposed Convs) reject default SSFP unless given explicit `precision`.
- **Normalization & MatMul**: Normalization epsilon and accumulation types follow each operator's explicit settings; `MatMul` explicit `HMFP` settings are independent of the Linear/Conv SSFP policy.

For complete scope boundaries and unsupported modes, see [CAPABILITIES](CAPABILITIES.md) and [KNOWN_LIMITATIONS](KNOWN_LIMITATIONS.md).

## Verification

Run unit and lint checks from the repository root with a matching SDK environment active:

```bash
pytest tests/test_tiiny_craft*.py -q
ruff check tiiny_export/vendor/tiiny_craft tests/test_tiiny_craft*.py
```

## License

`tiiny-craft` is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

SSFP Linear, Conv2d and MoE weights accept `bits=4, 5, 6, 7, 8`. Defaults remain W4.
Logical mantissas use INT8 and group-64 FP16 scales; XH2 Linear packs W5/W6/W7
into 20/24/28 bytes per 32 values through the existing TIINY-IR weight transforms.
Activation precision is selected independently.
