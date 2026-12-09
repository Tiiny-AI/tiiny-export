"""transformer_prefix_image: explicit fixed-shape runtime graph boundary."""

import tiiny_ir as tir

from .graph import GraphBuilder
from .transformer import (
    Conditioning,
    ImageInput,
    PrefixOutput,
    TransformerLayer,
    cache_ports,
)


def build_prefix_image(config, *, length=1024, prefix_capacity=17024, bits=8, attention_bits=None, ffn_bits=None):
    if length < 1 or length % 64 or prefix_capacity < length or prefix_capacity % 64:
        raise ValueError("DiT bucket and prefix capacity must be 64-aligned, and prefix must cover one bucket")
    builder = GraphBuilder(bits)
    conditioning = builder.stage(Conditioning(config, bits, row=1), "transformer")
    projection = builder.stage(ImageInput(config, bits), "transformer")
    # Match the windowed target's physical projection weights at the larger prefix shape.
    layers = builder.stage(
        TransformerLayer(
            config,
            length,
            bits,
            write_back=True,
            causal=False,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            shard_channels=True,
        ),
        "transformer.transformer_blocks",
        indices=range(config.num_layers),
        layer_ports=cache_ports(config, prefix_capacity),
    )
    output = builder.stage(PrefixOutput(), "transformer")
    state = tir.TensorSpec((1, length, config.in_channels))
    frequency = tir.TensorSpec((2, 256))
    rope = tir.TensorSpec((1, length, 1, config.attention_head_dim))
    scalar = tir.TensorSpec((1,), "int32")
    mask = tir.TensorSpec((1, 1, 1, prefix_capacity))

    count = config.num_layers
    inputs = dict(
        zip(
            (
                "token_states",
                "timestep_frequency",
                "rope_cos",
                "rope_sin",
                "attention_mask",
                "past_seq_length",
                "current_input_length",
            ),
            (state, frequency, rope, rope, mask, scalar, scalar),
            strict=True,
        )
    )
    graph = tir.GraphBuilder(inputs)
    (
        token_states,
        timestep_frequency,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
    ) = graph.inputs
    _, modulation = graph.call(conditioning, timestep_frequency, outputs=2)
    hidden = graph.call(projection, token_states, outputs=1)
    with graph.loop(count):
        hidden = graph.call(
            layers,
            hidden,
            modulation,
            rope_cos,
            rope_sin,
            attention_mask,
            past_seq_length,
            current_input_length,
            outputs=(hidden,),
        )
    prefix_state = graph.call(output, hidden, outputs=1)
    forward = graph.build({"prefix_state": prefix_state})
    result = tir.TensorSpec((1, 1, config.hidden_size))
    return builder.finish(
        "transformer_prefix_image_" + str(length), "transformer_prefix_image", forward, inputs, {"prefix_state": result}
    )
