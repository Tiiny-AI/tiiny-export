# TiinyExample code style

**A reader should be able to open one model file and understand how to call its graphs.**
For each stage, show the tensors, port names, graph call and use of the result together.
The [architecture guide](architecture.md) explains the runtime and device lifetimes.

## Organize a model

Start with the smallest directory that supports the demo.

```text
tiiny_example/<family>/<model>/
    model.py       package loading, model API, graph inputs and inference
    demo.py        command parsing, logging setup and result presentation
    README.md      required package, extra dependencies and a runnable example
```

Keep request processing in execution order. A typical `generate` method validates the request,
prepares inputs, runs prefill, defines a local `decode_step` and calls the shared generation loop.
For image generation, show bucket selection, conditioning, denoising and VAE decoding in order.
For OCR, preserve the original item order when combining bucketed results.

Use a separate file for a substantial algorithm with its own tests, such as
[MOSS tiled VAE blending](../tiiny_example/image_gen/moss_image/tiled_vae.py).
Leave a short, single-use input dictionary beside its graph call. Do not add an executor class,
a forwarding `_run` method or a base model just to remove a few repeated lines.

## Write the graph call where the inputs are built

Treat the exporter and example as one interface. Use the logical names declared by the matching
Craft graph directly. This is the [Nemotron-H](../tiiny_example/llm/nemotron_h/model.py) prefill
contract for a chunk with shape `[1, tokens, hidden_size]`.

```python
current_length = chunk.shape[1]
padding = prefill_length - current_length
inputs = {
    "hidden": F.pad(chunk, (0, 0, 0, padding)),
    "past": torch.tensor([past_length], dtype=torch.int32),
    "current": torch.tensor([current_length], dtype=torch.int32),
    "linear_mask": (torch.arange(prefill_length)[None, :] < current_length).half(),
}
logits = prefill.run_named(inputs, outputs=("logits",))["logits"]
```

- Keep the exact keys visible. Use descriptive local names such as `past_length` and `current_length`.
- Read the prefill and decode declarations separately. Nemotron-H declares `linear_mask` for both.
  Decode supplies `torch.ones((1, 1), dtype=torch.float16)`. A graph with no mask port omits the key.
- When a port changes, update the export declaration, model call and tests together. Re-export
  affected packages. Do not probe aliases, pick the first output or infer a port from its position.
- Keep model-specific inputs such as position IDs, deepstack features and per-layer embeddings
  beside the call. Request only the outputs you consume.
- Where an image graph uses the ordered [Graph API](../tiiny_example/image_gen/common/graph.py),
  keep the argument list in graph order and the bucket-dependent additions visible at the call site.

### Choose the mask from the computation

| Graph operation | What the caller supplies | Reference |
| --- | --- | --- |
| Native causal attention with length ports | Cached and current lengths. The operator enforces causality internally. | [Standard LLM](../tiiny_example/llm/common/model.py) |
| Multiplication in linear attention or recurrent layers | A `[1, S]` tensor with 1 for a real token and 0 for right padding, when declared. | [Qwen3.5](../tiiny_example/llm/qwen3_5/model.py) |
| Addition to sliding attention scores before softmax | A `[1, 1, S, K]` tensor with 0 for visible keys and the minimum FP16 value for blocked keys. | [Gemma4](../tiiny_example/llm/gemma4/model.py) |

Here `S` is the graph's query capacity and `K` is its mask width. A hybrid model can use multiple
mechanisms in the same pass. A multiplicative zero suppresses a padded token. An additive zero
leaves the attention score unchanged. Replacing one with the other changes the model.

## Decide what to share

| Question | Where the code belongs |
| --- | --- |
| Does it depend on a model's port names, mask semantics or request branches? | Keep it in that model's `model.py`. |
| Does it implement a reusable family algorithm? | Use the family directory, such as [llm/common/generation.py](../tiiny_example/llm/common/generation.py). Keep graph calls in the model callback. |
| Do multiple families use the same architecture math? | Put that math in `architectures/` and import it directly. Avoid importing another demo's model. |
| Does it manage device memory, SDK conversion or resource lifetimes? | Use `common/runtime/`. Keep family-specific branches out of this layer. |

Extract a helper when it has independent behavior worth testing, manages state or cleanup,
or serves real callers with the same semantics. Check whether the caller still shows which graph
runs and which values it consumes. If a helper hides both, move the call back into the model.

## Python and tensor conventions

- Follow [pyproject.toml](../pyproject.toml). Support Python 3.12–3.14. Use Ruff with a 120-character
  line length, double quotes, spaces and the configured E, F and I rules.
- Annotate public entry points and tensor boundaries. Prefer `torch.Tensor`, `torch.dtype` and
  `Mapping[str, torch.Tensor]` over `Any` for graph data. Use `@torch.inference_mode()` for inference.
- Keep host computation in Torch. Convert arrays at file, image or ONNX boundaries. Preserve a
  specialized numerical implementation when parity depends on it and test the resulting tensors.
  The session already handles port dtype conversion and contiguity.
- Import from the defining module, for example `from tiiny_example.common.runtime.craft import load_session`.
  Keep optional dependencies local to the paths that use them. Avoid compatibility re-exports.
- Validate shapes, token limits, supported buckets and required assets before expensive work.
  Include the unexpected value and expected range or shape in errors. Explain non-obvious constraints
  in comments, especially padding, cache order and position offsets.

## Model and CLI conventions

- Accept `model_dir: str | Path` and an optional `weight_manager` for resident models.
  Resolve the directory with `Path(model_dir).expanduser().resolve()`. Use
  [SessionOwner](../tiiny_example/common/runtime/resources.py) for resident sessions and
  context managers for temporary stages. Keep device setup out of module imports.
- Use `argparse` in `demo.py`. Follow [the text CLI](../tiiny_example/llm/common/demo.py) for
  `--model-dir`, `--prompt`, `--output` and shared generation flags. Use `--image-path` where appropriate.
  Accept `--log-level` with DEBUG, INFO, WARNING and ERROR, defaulting to INFO.
- Call `setup_logging` in the CLI and `get_logger(__name__)` in modules. Send progress, load time
  and throughput to stderr. Reserve stdout for results or write to the requested output file.
- Return the natural domain result. For shared text generation, preserve `prompt_tokens`,
  `generated_tokens`, `decode_steps`, `prefill_seconds`, `decode_seconds`, `prefill_tps`,
  `decode_tps` and `total_seconds`. See [token accounting](architecture.md#follow-a-request).

## Review a change

From the package directory, run the [CPU checks](../README.md#cpu-checks). Add tests at the
boundary where a mistake would first be visible.

| Change | Exercise | Assert |
| --- | --- | --- |
| LLM inputs | Full and partial chunks, one-token generation, EOS, prefill and decode port sets | Named inputs, actual lengths, positions, mask values and decode call count |
| Session or cache | Failed load, repeated requests, shared buffers, output held after close | Cleanup order, correct state rotation, stable host output and external manager ownership |
| Vision, OCR or image generation | Bucket boundary, padded batch, tiling overlap or fixed seed | Valid output extent, item order, tensor layout and numerical agreement |

See the [generation](../tests/test_generation.py), [runtime](../tests/test_runtime.py) and
[image tensor](../tests/test_image_tensors.py) tests. Run the changed demo's `--help` as an import check.

For device validation, use the same package, prompt, seed, bucket and sampling settings on both
revisions. Compare logits, token IDs, embeddings or pixels as appropriate. Repeat the request on
the same model instance to catch stale state. Record the tested profiles, comparison criterion
and any untested paths. Distinguish regression parity from answer quality.
