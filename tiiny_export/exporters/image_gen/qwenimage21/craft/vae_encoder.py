"""vae_encoder: explicit single-frame tile graph boundary."""

import tiiny_ir as tir

from .graph import GraphBuilder
from .vae import VAEEncoder


def build_vae_encoder(config, *, tile=(512, 512), bits=8):
    if min(tile) < 16 or any(x % 16 for x in tile) or (tile[0] // 16 * (tile[1] // 16)) % 64:
        raise ValueError("VAE tiles require multiples of 16 and a latent area divisible by 64")
    builder = GraphBuilder(bits)
    encode = builder.stage(VAEEncoder(config, tile, bits), "vae")
    image = tir.TensorSpec((1, config.in_channels, *tile))
    graph = tir.GraphBuilder({"image": image})
    (img,) = graph.inputs
    forward = graph.build({"latent_sample": graph.call(encode, img, outputs=1)})

    result = tir.TensorSpec((1, config.z_dim, tile[0] // 16, tile[1] // 16))
    return builder.finish(
        f"vae_encoder_{tile[1]}x{tile[0]}", "vae_encoder", forward, {"image": image}, {"latent_sample": result}
    )
