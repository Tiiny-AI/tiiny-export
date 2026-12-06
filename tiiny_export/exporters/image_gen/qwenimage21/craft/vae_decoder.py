"""vae_decoder: explicit single-frame tile graph boundary."""

import tiiny_ir as tir

from .graph import GraphBuilder
from .vae import VAEDecoder


def build_vae_decoder(config, *, tile=(512, 512), bits=8):
    if min(tile) < 16 or any(x % 16 for x in tile) or (tile[0] // 16 * (tile[1] // 16)) % 64:
        raise ValueError("VAE tiles require multiples of 16 and a latent area divisible by 64")
    builder = GraphBuilder(bits)
    decode = builder.stage(VAEDecoder(config, tile, bits), "vae")
    latent = tir.TensorSpec((1, config.z_dim, 1, tile[0] // 16, tile[1] // 16))
    graph = tir.GraphBuilder({"latent_sample": latent})
    (lat,) = graph.inputs
    forward = graph.build({"sample": graph.call(decode, lat, outputs=1)})

    result = tir.TensorSpec((1, config.out_channels, *tile))
    return builder.finish(
        f"vae_decoder_{tile[1]}x{tile[0]}", "vae_decoder", forward, {"latent_sample": latent}, {"sample": result}
    )
