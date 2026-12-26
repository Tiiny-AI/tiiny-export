# Native Craft Backend

The native Craft backend builds XH2 MLIR directly with `tiiny_craft` and compiles it through the native SDK.
Each component declares its static schedule, shape buckets, and checkpoint bindings; blocks compile and cache independently, then link into a device entry per bucket.

## Build and Diagnostic Entry Points

Full export, stage reruns, and `package` all go through `tiiny-export`. Every Craft build group returns a `CraftBundle` containing bucket HMM graphs, `ports.json` manifests, and unified `<component>/{weights.bin,weights.bin.json}` weight packages.

Ad-hoc MLIR inspection and single-component compilation can invoke `<Model>CraftPipeline.export_mlir()` / `.compile()` directly from an external script (families that still define a standalone `main()` also accept `python -m tiiny_export.exporters.<family>.<model>.craft.export mlir|compile`).

Graph compilation keeps the weight resolver in the parent process; parallel workers compile individual buckets and return prepared handles, and the parent materializes real weights once per shared bundle.

### Component Lifecycle

```text
ComponentSpec / CraftBuildGroup
  → CraftExportPipeline.build_graphs(): list[CraftGraphSpec]
  → per-bucket compile dispatch (serial or parallel workers)
  → deferred checkpoint materialization per weight_group into one CraftBundle
  → artifact registry (artifacts.json) and runtime config.json packaging
```

- `build_graphs()` reads model configuration and tensor headers only; checkpoint payloads are deferred until bundle materialization.
- Representative compile samples are decoupled from deployment checkpoint tensors so warm compilation can reuse block and schedule caches without reading weights.
- Cache directories follow `CraftCacheLayout`: `sdk/`, `compile_samples/<group>/`, `quantized_params/<group>/`, and `baked_params/<group>/`.

## Supported Models

Supported model types are registered in [registry.py](../../tiiny_export/exporters/registry.py) and indexed by family under the [Model Catalog](../models/README.md) (`llm`, `ocr`, `embedding`, and `image_gen`). Each model's `craft/specs.py` declares its components, buckets, and build groups.

## Command

```bash
tiiny-export --model-type qwen3_4b --model-dir /models/Qwen3-4B-Instruct-2507 \
  --output-dir output
```

`artifacts.json` records materialized HMMs, `ports.json`, and weight packages. `tiiny-export --model-type <type> package` reuses existing compiled artifacts without recompilation or re-quantization; incomplete manifests or missing files fail explicitly.

## Schedule Form

Simple decoder families split each bucket into three compiled blocks linked by an `sdk_schedule`:

1. **Normal decoder block**: runs `num_layers - 1` iterations in an `scf.for` loop, taking one KV cache pair per layer.
2. **Last decoder block**: runs attention over the full current sequence, then gathers `current_input_length - 1` before the final FFN so only the last valid token enters FFN and LM head.
3. **Head block**: runs final RMSNorm + LM head on `[1, 1, hidden]` and outputs `[1, 1, vocab_size]`.

Hybrid, VLM, and diffusion families keep their own model-local schedule and state interfaces in `<model>/craft/graph.py`.

## Graph Interface

Each bucket declares its runtime ABI (input/output names, shapes, dtypes, and cache/shared port groups) in `<model>/craft/graph.py` and publishes exact physical-to-logical mappings in `ports.json`.

Typical LLM bucket interface:

| Input / Output | Shape | Dtype | Role |
|---|---|---|---|
| `inputs_embeds` / `hidden` | `[1, tokens, hidden_size]` | FP16 | Input embeddings for this bucket |
| `layer_ports.key` / `.value` | `[1, num_kv_heads, context_length, head_dim]` | FP16 / HMFP8 | Per-layer KV cache shared across prefill and decode |
| `past_seq_length` / `current_input_length` | `[1]` | INT32 | Valid cached length and new token count |
| `logits` | `[1, 1, vocab_size]` | FP16 | Last valid token logits |

Weights (including norms and projections) are compile-time bound parameters in `weights.bin`, never runtime graph inputs.

## Artifacts

A compiled Craft build group produces:

- `<component>_<bucket>.hmm`: compiled NPU graph per bucket;
- `<component>_<bucket>.ports.json`: logical-to-physical input, output, and cache port map;
- `<component>/weights.bin` and `<component>/weights.bin.json`: unified shared weight package across buckets in the build group.

## Diagnostic IR Layout

When diagnostic IR emission is enabled (`mlir` subcommand or `emit_ir`), pre-optimization semantic IR is written under `ir/` with one directory per bucket:

```text
ir/
  index.json
  prefill_s256_ctx65536/
    index.json
    schedule.mlir
    entry.mlir
    <block>.mlir
    <block>.readable.mlir
```

- `<block>.mlir` preserves full types, attributes, and semantic locations; `<block>.readable.mlir` elides large constant payloads for human inspection.
- `index.json` records block hashes, schedule edges, and parameter/checkpoint binding metadata. Debug IR is kept out of runtime `config.json`.

## Parameter Binding

Checkpoint tensors, logical module parameters, compiler operand slots, and output weight-package entries keep independent identities:

- `Parameter` owns the logical shape and dtype on a Craft module.
- `CheckpointBinding` declares source tensor keys and serializable `TensorTransform` operations (slice, stack, transpose, pad, etc.).
- `OperandBinding` maps each compiled operand slot back to its logical parameter, source transform plan, and quantized representation.

## Weight Binding

`tiiny_craft.weights` provides three entry types registered through `BindingRegistry` in `<model>/craft/weights.py`:

- `Weight`: standard checkpoint tensor (e.g., norm scales, biases);
- `QuantizationWeight`: checkpoint tensor quantized into SSFP/SEFP packed mantissa/scale operands;
- `DerivedConstant`: metadata-derived graph constant (e.g., precomputed RoPE cos/sin tables).

```python
registry = BindingRegistry()
registry.register_weight("model.layers.0.input_layernorm.weight")
registry.register_quantized("model.layers.0.self_attn.q_proj", bits=4)
registry.register_constant("model.rotary.cos", build_rope_cos)
```

`CraftWeightResolver` caches quantized weight payloads by source tensor fingerprint, transform plan, quantization config, and converter implementation fingerprint—never by shard filename or output path.

## Precision

Activations and norms run in FP16; linear projections follow the fixed default quantization policy (`exporter-porting-style` R6):

- Default: 4-bit SSFP weights (`--int8` selects 8-bit).
- `--quant-groups` allows per-group overrides (e.g., `attention=8,ffn=4,moe=4` for Gemma 4; accepted names differ by model family). Unsupported group names or bit widths fail explicitly.
- Native `FlashAttention` uses 8-bit Q/K/V/P by default and applies causal masking internally from `past_seq_length` and `current_input_length` without materializing an explicit causal mask tensor.

## Runtime Responsibilities

The runtime owns tokenization, embedding lookup, KV/state length bookkeeping, sampling, and image/tile pre- and post-processing. The compiled Craft graphs own static compute layers, internal last-token gather, and native MoE routing where supported.

## Limits

- Use manifest-based `package` for existing compiled artifacts; `--skip-postprocess` skips root `config.json` publication; `--reuse-artifacts` preserves already-completed stages.
- Unsupported checkpoint configurations (e.g., unsupported activations, attention bias, or dynamic `rope_scaling` on families that do not implement them) fail explicitly during graph construction.
- Each model directory under `tiiny_export/exporters/<family>/<model>/` must remain self-contained (no cross-model sibling imports).

## Source Layout

| Concern | Location |
|---|---|
| Shared Craft pipeline, builders, weights, IR/manifest emission | `tiiny_export/exporters/common/craft/{pipeline,build,llm,artifacts,inspect,weights}.py` |
| Shared SSFP quantization option parsing | `tiiny_export/core/quantization.py` |
| Weight registry, SSFP quantizer, and SEFP kernels | `tiiny_export/vendor/tiiny_craft/tiiny_craft/weights/{registry,quantization,sefp}.py` |
| Per-model Craft specs, graphs, weights, and export CLI | `tiiny_export/exporters/<family>/<model>/craft/{specs,graph,model,weights,export}.py` |
