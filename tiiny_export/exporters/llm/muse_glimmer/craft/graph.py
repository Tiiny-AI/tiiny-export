"""Static text and image port contracts for Muse."""

import tiiny_ir as tir

from tiiny_craft import nn
from tiiny_export.exporters.common.craft import kv_cache_ports

from .model import GlobalLayer, Head, LocalLayer


def build_decoder(cfg, seq, context, precision, *, taps=(), argmax_only: bool = False):
    features = {}
    cfg.validate(context, (seq,))
    bindings = nn.ModelBindings()
    mask_width = (cfg.sliding_window + seq - 1 + 15) // 16 * 16
    graph = tir.GraphBuilder(
        {
            "hidden": tir.TensorSpec((1, seq, cfg.hidden_size)),
            "past": tir.TensorSpec((1,), "int32"),
            "current": tir.TensorSpec((1,), "int32"),
            "mask": tir.TensorSpec((1, 1, seq, mask_width)),
        }
    )
    hidden, past, current, mask = graph.inputs
    shape = (1, cfg.num_key_value_heads, context, cfg.head_dim)
    for index, kind in enumerate(cfg.layer_types):
        local = kind == "sliding_attention"
        layer = LocalLayer if local else GlobalLayer
        stage = bindings.bind_model(
            layer(cfg, index, seq, context, precision),
            prefix="model.language_model.layers",
            logical_prefix="layers",
            indices=(index,),
            layer_ports=kv_cache_ports(shape, cache_hmfp=precision.cache_hmfp and not local),
        )
        if local:
            hidden = graph.call(stage, hidden, past, current, mask, outputs=1)
        else:
            hidden = graph.call(stage, hidden, past, current, outputs=1)
        if index in taps:
            features[f"tap_{index}"] = hidden
    head = bindings.bind_model(Head(cfg, precision.head_weights, argmax_only=argmax_only))
    out_key = "next_token" if argmax_only else "logits"
    return graph.build({out_key: graph.call(head, hidden, current, outputs=1), **features}), bindings.finish()


def build_vision(theta, layers):
    from .vision import VisionEntry, VisionExit, VisionLayer

    bindings = nn.ModelBindings()
    graph = tir.GraphBuilder({"pixel_values": tir.TensorSpec((1, 1024, 1216))})
    entry = bindings.bind_model(VisionEntry(), prefix="model.vision_tower", logical_prefix="entry")
    hidden = graph.call(entry, graph.inputs[0], outputs=1)
    for index in range(layers):
        stage = bindings.bind_model(
            VisionLayer(theta), prefix="model.vision_tower.layers", logical_prefix="layers", indices=(index,)
        )
        hidden = graph.call(stage, hidden, outputs=1)
    projector = bindings.bind_model(VisionExit(), prefix="model", logical_prefix="projector")
    return graph.build({"image_embeds": graph.call(projector, hidden, outputs=1)}), bindings.finish()


def build_assistant():
    from .assistant import CONTEXT, WIDTH, AttentionOut, D, Features, FFOut, Final, H, N, PreAttn, PreFF, Q, Selector

    bindings = nn.ModelBindings()
    rot = tir.TensorSpec((1, 1, N, D))
    graph = tir.GraphBuilder(
        {
            "hidden": tir.TensorSpec((1, WIDTH, H)),
            "taps": tir.TensorSpec((1, CONTEXT, H * 5)),
            "cos": rot,
            "sin": rot,
            "mask": tir.TensorSpec((1, Q, WIDTH, N)),
        }
    )
    hidden, taps, cos, sin, mask = graph.inputs
    context = graph.call(bindings.bind_model(Features()), taps, outputs=1)
    for i in range(5):
        # Separate convolution and dense stages to bound the compiler's tiling problem.
        attn_in, attn_out, ff_in, ff_out = (
            bindings.bind_model(part(), prefix="layers", logical_prefix=f"part{j}", indices=(i,))
            for j, part in enumerate((PreAttn, AttentionOut, PreFF, FFOut))
        )
        y, kernel = graph.call(attn_in, hidden, outputs=2)
        hidden = graph.call(attn_out, hidden, y, kernel, context, cos, sin, mask, outputs=1)
        y, kernel = graph.call(ff_in, hidden, outputs=2)
        hidden = graph.call(ff_out, hidden, y, kernel, outputs=1)
    proposal = graph.call(bindings.bind_model(Final()), hidden, outputs=1)
    selector = bindings.bind_model(Selector(), prefix="candidate_selector")
    gate = graph.call(selector, proposal, outputs=1)
    return graph.build({"proposal": proposal, "gate": gate}), bindings.finish()


def build_verify(cfg, width, context, precision, *, rolling, argmax_only: bool = False):
    from ..specs import TAPS
    from .verifier import FINISH, BlockHead, GlobalRow, LocalRow, MaskedLocal, PairHead, Project

    scalar = tir.TensorSpec((1,), "int32")
    params = {"hidden": tir.TensorSpec((1, width, cfg.hidden_size)), "current": scalar}
    for row in range(width):
        params[f"past{row}"] = scalar
        if rolling:
            params[f"mask{row}"] = tir.TensorSpec((1, 1, 1, cfg.sliding_window))
    if not rolling:
        params.update(
            length=scalar,
            valid=tir.TensorSpec((1, width, cfg.sliding_window, 1)),
            mask=tir.TensorSpec((1, 1, width, cfg.sliding_window)),
        )
    graph = tir.GraphBuilder(params)
    bindings = nn.ModelBindings()
    hidden = graph.input("hidden")
    shape = (1, cfg.num_key_value_heads, context, cfg.head_dim)
    outputs = {}
    for i, kind in enumerate(cfg.layer_types):
        local = kind == "sliding_attention"
        opts = dict(prefix="model.language_model.layers", logical_prefix="layers", indices=(i,))
        if local and not rolling:
            layer = bindings.bind_model(
                MaskedLocal(cfg, i, width, context, precision),
                layer_ports=kv_cache_ports(shape, cache_hmfp=False),
                **opts,
            )
            hidden = graph.call(
                layer,
                hidden,
                graph.input("past0"),
                graph.input("length"),
                graph.input("valid"),
                graph.input("mask"),
                outputs=1,
            )
        else:
            project = bindings.bind_model(Project(cfg, i, precision), **opts)
            residual, q, k, v, gate = graph.call(project, hidden, outputs=5)
            if not local:
                outputs[f"v_{i}"] = v
            rows = []
            for j in range(width):
                layer = LocalRow if local else GlobalRow
                ports = kv_cache_ports(shape, cache_hmfp=not local)
                stage = bindings.bind_model(layer(cfg, local, context, precision, j), layer_ports=ports, **opts)
                args = (residual, q, k, v, gate, graph.input(f"past{j}"), graph.input("current"))
                if local:
                    args += (graph.input(f"mask{j}"),)
                rows.append(graph.call(stage, *args, outputs=1))
            finish = bindings.bind_model(FINISH[width](cfg, precision), **opts)
            hidden = graph.call(finish, *rows, outputs=1)
        if i in TAPS:
            outputs[f"tap_{i}"] = hidden
    bits = precision.head_weights
    head = (
        PairHead(cfg, bits, argmax_only=argmax_only)
        if width == 2
        else BlockHead(cfg, bits, width, argmax_only=argmax_only)
    )
    out_key = "next_tokens" if argmax_only else "logits"
    outputs[out_key] = graph.call(bindings.bind_model(head), hidden, outputs=1)
    return graph.build(outputs), bindings.finish()


def build_repair(cfg, width, context, precision):
    from .verifier import Repair

    layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    scalar = tir.TensorSpec((1,), "int32")
    params = {
        "q": tir.TensorSpec((1, 32, 1, 128)),
        "k": tir.TensorSpec((1, 2, 1, 128)),
        "past": scalar,
        "current": scalar,
        "idx": scalar,
    }
    params.update({f"v_{i}": tir.TensorSpec((1, width, 256)) for i in layers})
    graph = tir.GraphBuilder(params)
    bindings = nn.ModelBindings()
    results = {}
    for i in layers:
        ports = kv_cache_ports((1, 2, context, 128), cache_hmfp=True)
        stage = bindings.bind_component(Repair(cfg, context, precision), logical_prefix=f"update{i}", layer_ports=ports)
        args = [graph.input(k) for k in ("q", "k", f"v_{i}", "past", "current", "idx")]
        results[f"dummy_{i}"] = graph.call(stage, *args, outputs=1)
    return graph.build(results), bindings.finish()


def build_scores(cfg, width, *, indices=None):
    from .verifier import Shortlist, Winner

    bindings = nn.ModelBindings()
    if indices is None:
        graph = tir.GraphBuilder({"logits": tir.TensorSpec((1, width, cfg.vocab_size))})
        head = bindings.bind_component(Winner(), logical_prefix="winner")
    else:
        graph = tir.GraphBuilder({"hidden": tir.TensorSpec((1, width, cfg.hidden_size))})
        head = bindings.bind_model(Shortlist(cfg, indices))
    scores, ids = graph.call(head, graph.inputs[0], outputs=2)
    return graph.build({"scores": scores, "candidates": ids}), bindings.finish()
