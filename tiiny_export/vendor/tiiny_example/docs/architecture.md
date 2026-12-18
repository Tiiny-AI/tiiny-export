# TiinyExample architecture

TiinyExample runs an exported model package on Tiiny Pocket. Start with the model's
`model.py` to see how one request turns into graph calls. Start with
[`common/runtime/`](../tiiny_example/common/runtime/) when a port, buffer or device operation behaves unexpectedly.
The [code style guide](code-style.md) covers how to change either layer.

## Follow a request

For a standard text model, the path from the command line to the device is short.

```text
llm/common/demo.py       parse arguments, open the model, report the result
  LLMModel.generate      tokenize, embed, split into prefill chunks
    prefill.run_named    upload named inputs, run, sync, download logits
  generate_tokens        sample the first token and decide whether to continue
    decode_step          prepare one token and its position in model.py
      decode.run_named   reuse device caches, download the next logits
```

[LLMModel](../tiiny_example/llm/common/model.py) owns both graph calls.
[generate_tokens](../tiiny_example/llm/common/generation.py) owns sampling, EOS handling and accounting.
Its callback takes a token ID and a past length. It knows nothing about the graph's port names or masks.

For a five-token prompt and a prefill capacity of four, the model makes these calls.

| Call | Tokens uploaded | Cached length | Current length | Linear mask, if declared |
| --- | --- | ---: | ---: | --- |
| Prefill 1 | A B C D | 0 | 4 | `[1, 1, 1, 1]` |
| Prefill 2 | E pad pad pad | 4 | 1 | `[1, 0, 0, 0]` |
| First decode | First sampled token | 5 | 1 | `[1]` |

The last prefill result already predicts the first generated token. A one-token request ends there.
Padding never advances the cached length. In the shared loop, `generated_tokens` excludes EOS,
`decode_steps` counts calls including the one that predicts EOS, and `decode_tps` uses elapsed
decode-loop time including sampling. With no decode calls, throughput is zero.

## Where the code lives

| Area | Owns | Example |
| --- | --- | --- |
| Model directory | Public API, request branching, tensor construction, graph calls and output interpretation | [Qwen3.5](../tiiny_example/llm/qwen3_5/model.py) |
| Family `common/` | Behavior shared by models in one family | [Attention pair loading](../tiiny_example/llm/common/cache.py), [image buckets](../tiiny_example/image_gen/common/graph.py) |
| `architectures/` | Architecture-specific math or preprocessing used across families | [Qwen3-VL positions](../tiiny_example/architectures/qwen3_vl/rope.py), [SigLIP](../tiiny_example/architectures/siglip.py) |
| `common/` | Tokenization, sampling, streaming, logging and other reusable host utilities | [Sampler](../tiiny_example/common/sampler.py) |
| `common/runtime/` | Package resources, port resolution, host transfers, execution and device bindings | [HmSession](../tiiny_example/common/runtime/session.py), [CraftSession](../tiiny_example/common/runtime/craft.py) |
| `tiiny_runtime` | Native HMM loading, device memory, execution and data layout conversion | [Native runtime](../../tiiny_runtime/README.md) |

Other families have different request flows. Follow the code that owns the decision you need to change.

- [Qwen3.5](../tiiny_example/llm/qwen3_5/model.py) shares hybrid recurrent (`conv`/`state`) and full-attention KV caches across prefill and decode. When `config.json` includes `mtp`, it additionally loads `verify`, zero-weight `gdn_commit`, and `mtp` (`prefill`/`catchup`/`decode`) sessions coordinated by [HybridStatePool](../tiiny_example/llm/qwen3_5/state.py) and [generate_mtp_tokens](../tiiny_example/llm/qwen3_5/mtp.py).
- [Qwen3-VL](../tiiny_example/llm/qwen3_vl/model.py) places image features in the relevant prefill windows and supplies three position axes. Decode supplies zero deepstack features.
- [Embedding](../tiiny_example/embedding/common/model.py) consumes all prompt chunks and returns the last token's hidden state. The concrete model decides how to pool or normalize its result.
- [PP-OCRv6](../tiiny_example/ocr/pp_ocrv6/model.py) batches recognition inputs by width, pads the batch and passes outputs to the CTC decoder.
- [Krea 2](../tiiny_example/image_gen/krea2/model.py) selects a transformer bucket, keeps it loaded across denoising steps and releases it before the next stage.

## From a package to a session

1. Read `config.json` relative to the supplied model directory. It identifies graphs, port descriptors,
   weights, tokenizer or processor assets, and model-specific settings. The exporter owns compilation
   and packaging. A demo should work without importing an exporter or opening a source checkpoint.
2. Install the declared [weight packages](../tiiny_example/common/runtime/weights.py) before opening
   their graphs. Several graphs can share one weight package.
3. Pass the declared HMM and port paths to [load_session](../tiiny_example/common/runtime/craft.py).
   With a descriptor, `CraftSession` resolves logical names through [PortMap](../tiiny_example/common/runtime/ports.py).
   Without one, `HmSession` addresses physical ports directly.
4. For LLM text graphs, both `prefill_ports_path` and `decode_ports_path` are required.
   The exporter and the example share one contract. Write the declared names directly in the model.
   A shared logical input can feed several physical ports. Pass one value under its logical name.

### Text graph inputs

The following are host inputs for the current export definitions. Each example requests `logits`.
Sequential Craft graphs expose the implicit `hidden` input and the fields of the shared port bundle.

| Model | Host inputs for prefill and decode |
| --- | --- |
| Standard text and MiniCPM-V 4.5 | `hidden`, `valid`, `current` |
| Gemma4 | `hidden`, `valid`, `current`, `attention_mask` |
| Gemma4-E | Gemma4 inputs plus `per_layer_embeddings` |
| GPT-OSS | `hidden`, `past`, `current`, `mask` |
| Nemotron-H | `hidden`, `past`, `current`, `linear_mask` |
| MiniCPM-V 4.6 | `hidden`, `position_ids`, `valid`, `current`, `linear_mask` |
| Qwen3.5 dense and MoE | `hidden`, `time_position_ids`, `height_position_ids`, `width_position_ids`, `valid`, `current`, `linear_mask` |
| Qwen3-VL dense and MoE | `inputs_embeds`, `time_position_ids`, `height_position_ids`, `width_position_ids`, `past_seq_length`, `current_input_length`, `deepstack_image_embeds_0`, `deepstack_image_embeds_1`, `deepstack_image_embeds_2` |

The names `valid`, `past` and `past_seq_length` describe the same quantity in different graphs.
Each graph has one spelling. If a package declares a different interface, regenerate it with the matching exporter.

### Image graphs

Fixed image graphs use [load_graph_session](../tiiny_example/image_gen/common/graph.py). It opens an
`HmSession`, initializes scratch buffers and checks host input shapes. For `<stem>_graph.strip.hmm`,
the loader looks for `ports/<stem>.json`. The descriptor identifies anonymous scratch ports.
The image `Graph` class also recognizes `sdk_scratch` and cache names containing `cache_input`.
Only the remaining host inputs belong in the call.

## Tensor and memory ownership

| Object | Lifetime and responsibilities |
| --- | --- |
| Host input | The model passes a `torch.Tensor`. `HmSession` detaches it, converts it to the port dtype on CPU, makes it contiguous and hands a NumPy view to the SDK. |
| Host output | The SDK downloads into a fresh host allocation. `torch.from_numpy` shares that allocation. The tensor remains valid across subsequent runs and session close. |
| KV cache | Bind corresponding device inputs across prefill and decode. Craft matches each role and its occurrence within that role. Repeated roles must preserve layer order. |
| Recurrent state | The session keeps separate input and output buffers. After synchronization it rotates them and updates linked consumers. Aliasing input and output violates the runtime's overlap check. |
| Session and weights | [SessionOwner](../tiiny_example/common/runtime/resources.py) releases sessions in reverse order, including after a partial load. It closes a manager it created. The caller retains an injected manager and its resident installations. |

Use `run_named` for synchronous execution. It uploads inputs, runs the graph, synchronizes and
downloads the requested outputs. Use `outputs=()` for a device-only step. When scheduling manually,
pair `run()` with `sync()` on the session so recurrent buffers rotate exactly once. Reset request-local
state before an independent prompt and rebind consumers when the model requires it.

For a stage with temporary weights, [installed_weights](../tiiny_example/common/runtime/weights.py)
uninstalls the stage's hashes on context exit. Close dependent sessions first. Keep an external
manager alive across the stages that borrow it.

## When a package changes

For a missing input, compare the model's dictionary with the failing bucket's logical inputs,
shared ports and physical names. For incorrect results after the first chunk, inspect lengths,
padding, positions and cache bindings. For errors on the second request, check reset and buffer
rotation before changing sampling.

If a required value cannot be supplied from existing assets or metadata, coordinate the change
with the exporter. Record the affected graphs, port names, shapes, dtypes, cache roles and config
fields. Regenerate and test the matching package. Never silently reinterpret a tensor layout.
