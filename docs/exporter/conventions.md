# Exporter Naming and Layout Conventions

Use this guide when adding, porting or reviewing an exporter. It defines the names and
file order shared by every model family. Behavioral rules stay in
[Exporter Architecture](architecture.md) and [Native Craft Backend](craft.md);
repository-wide invariants stay in [AGENTS.md](../../AGENTS.md).

## Public Identifiers

These names are consumed by users, scripts, manifests and runtime packages. Change them
only with the compatibility work described in [AGENTS.md](../../AGENTS.md).

### Model type

`--model-type` is a lowercase slug matching `^[a-z][a-z0-9]*(?:[._][a-z0-9]+)*$`:

```text
<family>[_<variant>][_<size>][_<active>]
```

- Use the established compact family token without re-segmenting product letters:
  `qwen3`, `qwen3_5`, `gemma4`, `gpt_oss`, `minicpmv4_5`,
  `pp_ocrv6`, `firered_ocr`, `nemotron_3`.
- Flatten a dotted generation number in the family segment: `Qwen3.5` → `qwen3_5`,
  `Qwen3.6` → `qwen3_6`, `Llama-3.1` → `llama_3_1`.
- Keep the size token exactly as the checkpoint names it. Do not convert units or drop
  the decimal point: `qwen3_0.6b`, `qwen3_5_0.8b`, `qwen3_embedding_0.6b`, `llama_3_1_8b`.
- Append active parameters for sparse models: `qwen3_30b_a3b`, `gemma4_26b_a4b`.
- A model type maps to exactly one entry in `exporters/registry.py` and one entry in
  the family's `MODELS` dict. Do not add separators, uppercase or re-spelled sizes.

### Stage names

A stage is one artifact-producing component. Use these shared names before inventing a
model-specific one:

| Stage | Artifact |
|---|---|
| `llm` | Generative decoder: text LLM, VLM/OCR text tower, embedding decoder with LM head |
| `vision_encoder` | Vision tower |
| `text_encoder` | Embedding/reranker text backbone without a generation head |
| `transformer` | Image generation DiT / diffusion transformer backbone |
| `vae_encoder`, `vae_decoder` | Variational autoencoder encoder and decoder |
| `text_recognition` | Dedicated recognition head (PP-OCRv6) |
| `sam_encoder`, `clip_projector` | Unlimited-OCR visual components |

Numeric buckets are artifact keys, never stage names. Copy steps such as embeddings,
tokenizers and generation configs are postprocessing callbacks, not stages.

### Artifact filenames

- Native Craft components write compiled bundles under `<component_dir>/`:
  `weights.bin`, `weights.bin.json`, `<stem>.hmm`, and `<stem>.ports.json`.
- CPU ONNX components (`kind="cpu_onnx"`, `*_cpu_export.py`) use:

```text
{model_name}_{stage_name}_{bucket}_cpu[_opset{N}].onnx
```

- `model_name` is the runtime package name (`--output-name`), not `model_type`.
- Buckets use stable shape tokens:
  - decoder: `{max_sequence_length}_{input_sequence_length}` (`65536_256`, `65536_1`)
  - vision: `{width}x{height}` (`768x768`)
  - recognition: `{height}x{width}` (`48x320`)
  - dynamic axis: `dynamic`
- Keep sub-variants before the bucket and opsets last: `sam_encoder_global_1024_cpu_opset21.onnx`.
- For CPU ONNX modules, the exported filename and `get_expected_<stage>_onnx()` must produce
  the same name from the same inputs.

### Work directories

Use the component pipeline default:

```text
work_dirs/<model_name>_<stage_name>/
```

CPU ONNX stages write the graph directly into their stage directory; Craft build groups write bundles per group and persist paths into `artifacts.json`. Do not
override `_component_output_dir()` unless a component genuinely needs another location.

### Runtime config fields

`config.json` keys are the runtime ABI. `prefill_path`, `decode_path`,
`hmm_*_path`, `weight_manifests`, `vision_ports_path`, `dynamic_vision`,
`embedding_path`, `context_length`, `num_layers` and the model-specific
vision/codec fields are frozen: a rename requires the matching runtime change in the
same pull request. Exporter-internal spec fields are not part of this ABI and should
follow the Python naming rules below.

- LLM and Craft-capable embedding packages standardize external weights under
  `<component>/{weights.bin,weights.bin.json,<stem>.hmm}` and publish
  `weight_manifests: {component: "<component>/weights.bin.json"}` in `config.json`.
- Multimodal Craft packages emit a single-bucket dynamic ViT contract via
  `dynamic_vision` (or `vision.dynamic` for Gemma 4) and `vision_ports_path`.

Keep the file minimal: one key per decision the runtime cannot recover from the package -
which artifact to load, which policy to apply, which sizes to allocate. Do not copy graph
ABI (input or output names, shapes, dtypes) into it, and do not store prose, notes or
naming templates; both drift on the next re-export and cannot be validated. R7 in the
`exporter-porting-style` skill is the full rule, including the exception for loaders that
cannot parse the graph.

## Python Identifiers

| Kind | Pattern | Example |
|---|---|---|
| Exporter | `<Model>Exporter` | `Qwen3Exporter`, `MiniCPMV4_6Exporter` |
| Specs config | `<Model>Config` | `Qwen3_5Config`, `Gemma4Config` |
| Config builder | `<Model>ConfigBuilder` | `Qwen3_5ConfigBuilder` |
| Craft export script | `craft/export.py` | `CraftExportPipeline` subclass + `export_craft_bundle` |
| Craft weight resolver | `craft/weights.py` | `CraftWeightResolver` subclass |
| Craft build group | `craft/specs.py` | `CraftBuildGroup` + `make_craft_bundle_exporter(...)` |
| CPU ONNX script | `[<model>_]<component>_cpu_export.py` | `sensenova_pixel_head_cpu_export.py` |
| Native HF demo | `hf_demo.py` | `gemma4/hf_demo.py` |
| CPU ONNX entry | `export_component` / `get_expected_<stage>_onnx` | `get_expected_sam_encoder_onnx` |
| CLI helper | `main` | |

- `<Model>` preserves the family's CamelCase spelling with digits attached:
  `Qwen3_5`, `MiniCPMV4_5`, `PPOCRv6`.
- A specs config subclasses the shared `TextLLMExporterConfig`,
  `TextEmbeddingExporterConfig` or a local dataclass only when it adds fields; a plain
  alias is written as `<Model>Config = TextLLMExporterConfig`.
- Every CPU ONNX component module exposes one `export_component` and one
  `get_expected_<stage>_onnx`; callers import the module, not a renamed function.

## File Order

Keep imports sorted by `ruff` (`E`, `F`, `I`, line length 120) and start Python files
with `from __future__ import annotations`. Every maintained module has a one-line
docstring.

### `specs.py`

1. Module docstring: `"""Export specifications for <Model>."""`
2. Imports.
3. Named constants used by the topology (`GLOBAL_GRID_SIZE`, `VISION_TOKEN_ASSET`, ...).
4. `<Model>Config` dataclass or alias.
5. `MODELS: dict[str, <Model>Config]`.
6. `build_<component>_specs(...)` functions returning `list[ComponentSpec]`, in
   dependency order, with the import of the component modules inside the function.

### `exporter.py`

1. Module docstring: `"""Component-pipeline exporter for <Model>."""`
2. Imports.
3. `<Model>Exporter` class:
   1. stage names, `pipeline_kind`, `config_runtime_dependencies`
   2. `__init__`
   3. `_build_component_specs` and `_build_craft_groups`
   4. CPU ONNX export methods and their expected-path methods, paired in spec order (where applicable)
   5. asset-copy callbacks (`_copy_*`)
   6. `_build_config`
   7. `_build_model_post_steps`
   8. `_pipeline_title`
4. `create_exporter(model_type, **kwargs)`.

Keep `exporter.py` orchestration-only: no weight loading, dummy tensors, or graph
construction.

### `config_builder.py`

1. Module docstring: `"""Runtime config builder for <Model>."""`
2. Imports (`specs.py` and `common/craft/dynamic.py` helpers; never import from `.craft.*`).
3. `<Model>ConfigBuilder` (plus thin `build_config` wrapper if callers expect one).
4. Path helpers from `exporters/common/craft/dynamic.py` (`relpath_or_same`, `required_hmm`, `load_graph_inputs`, `inspect_kv_cache_precision`).
5. `build()` returning the validated `config.json` dict.

`model_name`, `model_family`, and bucket parameters are read from the config
declared in `specs.py`, never from the checkpoint directory name or the builder arguments.
`build()` validates the assembled dict before returning it.

### `craft/export.py`

1. Module docstring.
2. Imports.
3. `<Model>CraftPipeline(CraftExportPipeline)` overriding `graph_entries()` to return
   declarative `GraphEntry(name, builder)` pairs.
4. `export_craft_bundle(...)` returning a `CraftBundle`.

Standalone `main(argv=None)` / `__main__` entrypoints are optional (ad-hoc debugging can invoke
`<Model>CraftPipeline` from an external script); if `main()` is defined, guard it with
`if __name__ == "__main__": main()`.

### `*_cpu_export.py`

Only for model families with declared `kind="cpu_onnx"` components:

1. Module docstring and imports.
2. `export_component(...)`.
3. `get_expected_<stage>_onnx(...)`.
4. `main(argv=None)` and `if __name__ == "__main__": main()`.

Component functions take keyword-only shape arguments (`*`), put `model_dir`,
`model_name` and `output_dir` first, and share the parameter order used by the
expected-path function. Each model owns literal component declarations and quantization
options in its local `specs.py` / `craft/specs.py`; `exporter.py` wires build groups
and callbacks.

## Package Exports and Craft Module Layout

- Exporters separate Craft code under `<model_name>/craft/` (`specs.py`, `export.py`, `weights.py`,
  and component graph modules), leaving `exporter.py`, `specs.py`, `config_builder.py`, and
  any `*_cpu_export.py` or `native/` modules at `<model_name>/`.
- Keep `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py` SDK-free and torch-free
  at module import time (shared Craft ViT spec helpers belong in
  `exporters/common/craft_vision_specs.py`, outside `exporters/common/craft/`).
- Every model directory has an `__init__.py`; every `craft/__init__.py` stays lazy (never eagerly
  importing `tiiny_ir`/`tiiny_craft`).

## Runtime Assets

The tables the runtime looks up outside the graph (for example token embeddings or
per-layer embeddings) are exported as `.safetensors` files and declared in `specs.py`:

- Write every tensor asset as `.safetensors` (detaching, moving to CPU, and making each
  tensor contiguous before `save_file`); do not publish `.npy`, `.pt`, `.pth`, `.npz` or
  `.bin`, and do not keep both a `.pt` and a `.safetensors` copy of one table. Convert
  the source at export time instead of copying it.
- The asset name is declared by the family's `specs.py` `embeddings` / `AssetSpec`
  mapping and must match the filename written by the exporter.
- Use `token_embedding.safetensors` with the `{"weight": ...}` state-dict layout; every
  family and every config builder reads it with `safetensors.torch.load_file`.
- An asset is a table the runtime indexes by row: embedding, codebook, speaker, positional or
  timestep table. Weights consumed by a matmul, conv or norm (Linear/Conv/LayerNorm scale) mean a
  component is missing from the graph; ask before publishing them. The full rule is R6 in the
  `exporter-porting-style` skill.
- Fold any runtime-required scaling into the saved table (Gemma 4), and keep graph weights
  untouched. Deleting or renaming an asset requires the matching runtime change.

## Craft Graph Modules

`<model_name>/craft/` holds all native compiler-facing code. Behavioral contracts stay
in [Native Craft Backend](craft.md); this section fixes module responsibilities, headers,
and style.

### Choosing a Graph Style

Use one graph-construction style consistently within a model directory; do not mix both
within the same exporter:

- **Declarative `@program` / `@component` (`define(...)`)**: use for single-tower models
  with uniform layer loops and no dynamic token windowing or explicit workspace buffers
  (e.g., standard dense/MoE LLMs, embeddings, simple encoders; see
  [qwen3/craft/model.py](../../tiiny_export/exporters/llm/qwen3/craft/model.py)).
- **Explicit `tir.GraphBuilder` (`craft/graph.py` + `compose_*`)**: use for multi-tower
  models, dynamic token windowing (`graph.loop(active_tokens, ...)` / `graph.view`),
  explicit `graph.buffer` reuse, cross-graph shared KV/state caches, or heterogeneous
  segmented loops (all `image_gen` models and hybrid LLMs; see
  [qwenimage21/craft/graph.py](../../tiiny_export/exporters/image_gen/qwenimage21/craft/graph.py)).

### Responsibilities

- `craft/specs.py`: SDK-free `ComponentSpec`, `CraftBuildGroup`, quantization options,
  and `make_craft_bundle_exporter(...)`.
- `craft/weights.py`: `CraftWeightResolver` subclass using shared
  `index_safetensors_dir` / `index_safetensors_file` helpers and `TensorTransform` rules.
  Scope directory indexing (`checkpoint_dirs`) to the directories actually consumed by
  each `weight_group`, and never mutate checkpoint files on disk.
- `craft/graph.py`: all `build_*` graph boundary functions, explicit input/output
  `TensorSpec` mappings, single-source `finish_graph` helpers, `CACHE_PORT_FORMAT`, and
  cross-graph cache checks (e.g., `validate_cache_layouts`). Consolidating all graph
  boundaries in `craft/graph.py` avoids 30–60 line per-graph wrapper files and presents
  the whole model's graph I/O contracts in one place.
- `craft/<component>.py` (or `craft/model.py` for single-tower models): `nn.Module` /
  `nn.Model` layer declarations and pure `compose_*` dataflow functions operating on
  `tir.TensorHandle` values. Import `GraphBuilder` directly from
  `exporters.common.craft.graph` (never from sibling `.graph`) so the import DAG stays
  strictly acyclic.
- `craft/export.py`: `CraftExportPipeline` subclass implementing `graph_entries()` and
  `export_craft_bundle(...)` (standalone `main()` is optional and `__main__`-guarded if present).

### File headers

Every file starts with either:

1. A one-line module docstring describing the module's responsibility.
2. An upstream attribution comment block followed by a blank line and that docstring —
   only when the file adapts upstream computation. Keep the copyright lines and the
   reference URL verbatim; see
   [the LLM notices](../../tiiny_export/exporters/llm/THIRD_PARTY_NOTICES.txt).

Do not leave a file with neither header. Do not put an attribution block in a file that
does not copy upstream code.

### Style

- Prefer PEP 604/585 syntax (`dict[...]`, `list[...]`, `X | None`) and complete type
  annotations on all configs, `__init__`, `forward`, `compose_*`, and `build_*`
  signatures (use `CachePorts[T]` generics so `tir.TensorSpec` and `Tensor` share one
  typed contract). Keep `nn.Model.forward` positional-or-keyword without default values
  as required by `Module.as_block()`.
- Declare graph `inputs` and outputs as explicit dict literals rather than `dict(zip(...))`.
  Keep `tir.GraphBuilder(inputs)` and `graph.build(...)` in `craft/graph.py` (for
  example via `finish_graph` mapping each output name to `(handle, spec)` once) so
  `compose_*` stays free of hardcoded port names.
- Do not subclass `GraphBuilder` just to branch on `component == "..."`; pass
  `layer_input_format=...` explicitly when constructing cached graphs.
- Follow RAII module construction: instantiate operator classes (`RoPE`, `MaskedAdd`,
  `Resize2d`, `nn.AvgPool2d`, etc.) in `__init__`, not inline inside `forward`. Never
  allocate a bare `nn.Module()` shell and mutate attributes or bindings onto it from an
  outer class, or use dynamic `setattr` for `DerivedConstant` tables; define a small
  typed `nn.Module` subclass that initializes its own children and bindings. Isolate
  non-trivial `CheckpointBinding` / `TensorTransform` rules in `_configure_bindings()`.
- Keep `forward()` readable: split deeply nested single-line tensor expressions into
  named intermediate variables, avoid dummy placeholder arguments (use `None` in an
  internal helper when a variant omits an input such as `mask`), and remove constant
  uncontrollable switches or dead classes.
- Keep port names, graph input/output ordering, and schedule signatures stable unless the
  matching runtime change ships in the same pull request.
- Keep `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py` free of
  `tiiny_ir` / `tiiny_craft` imports at module import time.

### Reference Patterns

1. **Graph boundary (`craft/graph.py`) vs pure composer (`craft/<tower>.py`)**:

   ```python
   # craft/<tower>.py (imports GraphBuilder from common.craft.graph, never from .graph)
   def compose_prefix_text(
       builder: GraphBuilder,
       graph: tir.GraphBuilder,
       config: TransformerConfig,
       *,
       token_states: tir.TensorHandle,
       ...,
   ) -> tir.TensorHandle:
       layers = builder.stage(...)
       return graph.call(output, hidden, outputs=1)

   # craft/graph.py (single source for I/O specs and port names)
   def build_prefix_text(config: TransformerConfig, *, length: int = 512, bits: int = 8) -> ComponentGraph:
       inputs = {"token_states": tir.TensorSpec((1, length, config.hidden_size)), ...}
       builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
       graph = tir.GraphBuilder(inputs)
       token_states, ... = graph.inputs
       prefix_state = compose_prefix_text(builder, graph, config, token_states=token_states, ...)
       return finish_graph(
           builder, graph, name=f"transformer_prefix_text_{length}", component="transformer_prefix_text",
           inputs=inputs, outputs={"prefix_state": (prefix_state, tir.TensorSpec((1, 1, config.hidden_size)))},
       )
   ```

2. **RAII submodules and `__init__` op construction**:

   ```python
   # Avoid: bare nn.Module() shell + outer attribute/binding mutation + inline op in forward
   class Conditioning(nn.Model):
       def __init__(self, hidden: int, bits: int) -> None:
           self.modulation = nn.Module()
           self.modulation.projection = nn.Linear(hidden, 4 * hidden, bits=bits, bias=False)
           self.set_checkpoint_bindings({"modulation.projection.weight": CheckpointBinding("modulation.1.weight")})

       def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
           return RoPE()(x, cos, sin)

   # Prefer: typed RAII submodule owning its own binding + ops constructed in __init__
   class Modulation(nn.Module):
       def __init__(self, hidden: int, bits: int) -> None:
           self.projection = nn.Linear(hidden, 4 * hidden, bits=bits, bias=False)
           self.set_checkpoint_bindings({"projection.weight": CheckpointBinding("1.weight")})
           self.rope = RoPE()

       def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
           return self.rope(self.projection(silu(x)), cos, sin)
   ```

3. **Minimal per-group `CraftBuildGroup` (`craft/specs.py`)**:

   ```python
   # Only pass variable options and config files actually read by this group; keep fixed topology in specs.py.
   CraftBuildGroup(
       name="vision",
       components=("vision",),
       export_fn=_export_bundle,
       params={"components": ("vision",), "weight_options": {"vision": weights["vision"]}},
       checkpoint_configs=("text_encoder/config.json",),
   )
   ```

See the maintained multi-tower reference implementation in
[graph.py](../../tiiny_export/exporters/image_gen/qwenimage21/craft/graph.py),
[transformer.py](../../tiiny_export/exporters/image_gen/qwenimage21/craft/transformer.py), and
[specs.py](../../tiiny_export/exporters/image_gen/qwenimage21/craft/specs.py).

## Process Order

The component pipeline (`BaseComponentPipelineExporter`) owns the order; model code must not reorder it:

1. Build specs (`_build_component_specs`) and Craft build groups (`_build_craft_groups`) in dependency order.
2. Compile Craft build groups into `CraftBundle` packages (`CraftBuildGroup`) and record HMM, ports, and weight manifests in `artifacts.json`.
3. Export CPU ONNX stages (`kind="cpu_onnx"`, where declared) and copy graphs/external data.
4. Copy runtime-only assets (`kind="runtime"`).
5. Run model post steps (embeddings, tokenizer, generation config).
6. Validate required artifacts and write `config.json` from `config_builder.py` and `ArtifactRegistry`.

Model-specific work is declared through `_build_component_specs()`, `_build_craft_groups()`,
and `_build_model_post_steps()`. Do not splice a parent callback list by index.

## Review Checklist

- Registry key, `MODELS` key and docs table use the same model type.
- Every stage name comes from the shared table or has a documented reason.
- Craft bundles publish `<component>/{weights.bin,weights.bin.json,<stem>.hmm,<stem>.ports.json}`; CPU ONNX names satisfy `{model_name}_{stage_name}_{bucket}_cpu[_opset{N}].onnx`.
- Exporter and config classes follow the `<Model>Exporter` / `<Model>Config` patterns.
- `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py` import cleanly without `tiiny_ir` / `tiiny_craft`.
- `exporter.py` follows the method order above and stays orchestration-only.
- `craft/export.py` subclasses `CraftExportPipeline`, implements `graph_entries()`, exposes `export_craft_bundle(...)`, and (when `main()` is defined) guards it with `if __name__ == "__main__":`.
- `craft/weights.py` subclasses `CraftWeightResolver` and never mutates checkpoints on disk.
- Every runtime table is saved as `.safetensors` holding a row-lookup table rather than Linear/Conv/norm weights.
- Every `config.json` key has a runtime reader; no input/output names, shapes or dtypes are copied
  from the graph, and no field holds a sentence or a naming template.
- No runtime `config.json` field was renamed without its runtime change, and no asset
  filename changed without the matching runtime change.
- Craft graph boundaries live in `craft/graph.py` with explicit I/O dict literals and
  single-source output port names; tower modules import `common.craft.graph.GraphBuilder`
  acyclically, construct ops and RAII submodules in `__init__`, and avoid bare
  `nn.Module()` shells, `dict(zip(...))`, or constant dead switches.
