import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from tiiny_example.image_gen.minimax_h3_image import preprocessing as minimax
from tiiny_example.image_gen.moss_image import preprocessing as moss
from tiiny_example.image_gen.moss_image.cached_text import PrefillTextSession
from tiiny_example.image_gen.moss_image.tiled_vae import tiled_decode


class ImageTensorTests(unittest.TestCase):
    def test_text_inputs(self):
        embedding = torch.arange(32).view(4, 8).half()
        ids = [0, 2]
        for inputs in (
            minimax.text_encoder_inputs(ids, embedding, {}, 8),
            minimax.text_mrope_inputs(ids, embedding[ids], {}, 8),
            moss.text_encoder_inputs(ids, embedding, {"hidden_size": 8, "head_dim": 128}, 8),
        ):
            self.assertTrue(all(isinstance(v, torch.Tensor) for v in inputs.values()))
            torch.testing.assert_close(inputs["inputs_embeds"][0, :2], embedding[ids])
            self.assertEqual(torch.count_nonzero(inputs["inputs_embeds"][0, 2:]), 0)

    def test_minimax_latent_layout(self):
        latents = torch.arange(24 * 4 * 6).float().view(1, 24, 4, 6)
        profile = SimpleNamespace(height=64, width=96, image_tokens=6)
        tokens = minimax.patchify_latents(latents)
        padded = minimax.pad_rows(tokens, 8)
        torch.testing.assert_close(padded[:, -1], tokens[:, -1])
        torch.testing.assert_close(minimax.unpatchify_latents(padded, profile), latents)

    def test_moss_cached_text_padding(self):
        session = MagicMock()
        session.input_names = ("embed", "kcache_input0")
        session.input_shape.side_effect = {"embed": (1, 2, 8), "kcache_input0": (1, 1, 8, 8)}.__getitem__
        session.output.side_effect = [torch.ones(1, 2, 8), torch.full((1, 2, 8), 2.0)]
        inputs = moss.text_encoder_inputs([0, 1, 2], torch.ones(3, 8), {"hidden_size": 8, "head_dim": 128}, 4)
        features = PrefillTextSession(session).run_named(inputs)["text_features"]
        torch.testing.assert_close(features[0, :, 0], torch.tensor([1.0, 1.0, 2.0, 0.0]))
        self.assertEqual(session.run.call_count, 2)
        for call in session.set_input.call_args_list:
            self.assertIsInstance(call.args[1], torch.Tensor)

    def test_moss_vae_padding_and_overlap(self):
        settings = {"tile_sizes": ["32:32"], "tile_overlap_pixels": {"32:32": 16}}

        def decode(tile, key):
            self.assertEqual(tile.shape, (1, 3, 2, 2))
            return tile.repeat_interleave(16, -2).repeat_interleave(16, -1)

        latents = torch.arange(9).half().reshape(1, 3, 1, 3)
        output = tiled_decode(latents, settings, decode)
        torch.testing.assert_close(output, latents.float().repeat_interleave(16, -2).repeat_interleave(16, -1))
