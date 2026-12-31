"""CPU-only frame feedback and sampling, without a device session or an exported model."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from tiiny_example.tts.fish_drama3.model import CodebookEmbedding, Drama3Generation, Sampling


def _tables():
    rng = torch.Generator().manual_seed(7)
    return CodebookEmbedding(
        torch.randn(64, 8, generator=rng).half(),
        torch.randn(320, 8, generator=rng).half(),
        semantic_start_token_id=16,
        semantic_end_token_id=47,
        eos_token_id=3,
    )


def _logits(n, winner):
    scores = torch.full((1, 1, n), -100.0)
    scores[..., winner] = 100.0
    return scores


class Drama3Tests(unittest.TestCase):
    def test_codebook_tables_and_masks(self):
        tmp_path = Path(self.enterContext(TemporaryDirectory()))
        original = _tables()
        config = {
            "text_config": {"vocab_size": 64},
            "audio_decoder_config": {
                "dim": 8,
                "num_codebooks": 10,
                "vocab_size": 32,
                "vq_backbone_codebooks": 1,
                "vq_feature_placement": "backbone_partial",
            },
            "semantic_start_token_id": 16,
            "semantic_end_token_id": 47,
            "eos_token_id": 3,
        }
        meta = tmp_path / "config.json"
        meta.write_text(json.dumps(config))
        text = tmp_path / "token_embedding.safetensors"
        book = tmp_path / "codebook_embeddings.safetensors"
        save_file({"weight": original.text}, text)
        save_file({"weight": original.codebooks}, book)
        tables = CodebookEmbedding.from_files(meta, text, book)
        frames = torch.tensor(
            [[2] + [0] * 10, [16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [47, 31, 31, 2, 3, 4, 5, 6, 7, 8, 9]]
        )
        tables.validate_prompt(frames)
        fused = tables.embed_backbone(frames)
        torch.testing.assert_close(fused[0], tables.text[2])
        expected = (tables.text[[16, 47]] + tables.codebooks[[33, 63]]) / (2**0.5)
        torch.testing.assert_close(fused[1:], expected)
        unseen = tables.unseen(frames)
        self.assertFalse(unseen[0].any())
        expected = tables.codebooks[torch.arange(2, 10) * 33].float().sum(0).half()
        torch.testing.assert_close(unseen[1:], expected.expand(2, -1), atol=0.005, rtol=0)
        frames[1, 1] = 7
        with self.assertRaisesRegex(ValueError, "c0"):
            tables.validate_prompt(frames)
        frames[1, 2] = -1
        with self.assertRaisesRegex(ValueError, "index"):
            tables.validate_prompt(frames)

    def test_repeated_semantic_and_eos(self):
        for mode in (None, "argmax", "ras"):
            with self.subTest(mode=mode):
                self._check_repeat(mode)

    def _check_repeat(self, mode):
        tables = _tables()
        sampler = Sampling(reference_sampling=mode)
        history = torch.tensor([16, 3] + [2] * 14)
        logits = _logits(64, 18)
        # Force distinct first and alternate draws, in sorted [EOS, semantic...] candidate order.
        first = 1

        def draw(_sampler, scores, generator, *, retry=False):
            self.assertEqual(len(scores), 33)
            return 3 if retry else first

        with patch.object(Sampling, "_draw", draw):
            self.assertEqual(sampler.main(logits, tables.candidates, history, 3), 18)
            self.assertEqual(sampler.main(logits, tables.candidates, torch.cat((history, torch.tensor([2]))), 3), 16)
            first = 0
            self.assertEqual(sampler.main(logits, tables.candidates, history, 3), 3 if mode is None else 18)

    def test_reference_sampling_limits_only_residual_ids(self):
        logits = _logits(4096, 3300)
        logits[..., 1000] = 20
        self.assertEqual(Sampling(top_k=1).residual(logits), 3300)
        # No legal ID passes the initial filter. Always retain the best legal column.
        for mode in ("argmax", "ras"):
            sampler = Sampling(reference_sampling=mode, top_k=0, top_p=1, epsilon_cutoff=0.9)
            self.assertEqual(sampler.residual(logits), 1000)
        with self.assertRaisesRegex(ValueError, "top_k"):
            Sampling(top_k=0)
        with self.assertRaisesRegex(ValueError, "epsilon_cutoff"):
            Sampling(epsilon_cutoff=0.01)
        with self.assertRaises(FloatingPointError):
            Sampling().residual(torch.tensor([float("nan")]))

    def test_sampling_uses_full_distribution_and_preserves_draw_order(self):
        scores = torch.tensor([0.45, 0.30, 0.25]).log()
        # Rank 1 crosses top_p on the original distribution. Rank 0 alone is below it.
        sampler = Sampling(temperature=1, top_k=2, top_p=0.7)
        self.assertEqual(sampler.residual(scores), 0)
        tables = _tables()
        logits = _logits(64, 0)
        logits[..., 17] = 1
        gen = torch.Generator().manual_seed(29)
        self.assertEqual(sampler.main(logits, tables.candidates, torch.tensor([2]), 3, generator=gen), 17)
        ref = torch.Generator().manual_seed(29)
        for _ in range(2):
            torch.empty(33).exponential_(generator=ref)
        self.assertTrue(torch.equal(gen.get_state(), ref.get_state()))
        logits[..., 3] = float("inf")
        with self.assertRaises(FloatingPointError):
            sampler.main(logits, tables.candidates, torch.tensor([2]), 3)

    def test_prefill_boundary_feedback_and_eos(self):
        tables = _tables()
        prompt = torch.zeros(258, 11, dtype=torch.long)
        prompt[:, 0] = 2
        prompt[256] = torch.tensor([16] + list(range(10)))
        prompt[257, 0] = 3
        calls = []
        expected_frame = torch.tensor([[21, 5, 1, 2, 3, 4, 5, 6, 7, 8, 9]])

        def run(name, inputs):
            x = inputs["hidden"]
            length = x.shape[1]
            start, count = int(inputs["valid"]), int(inputs["current"])
            positions = inputs["position_ids"]
            self.assertEqual(positions.dtype, torch.int32)
            self.assertFalse(positions[count:].any())
            self.assertTrue(torch.equal(positions[:count], torch.arange(start, start + count)))
            calls.append((name, start, count, length))
            if name == "llm":
                self.assertEqual(int(inputs["linear_mask"].sum()), count)
                if length == 1:
                    torch.testing.assert_close(x[0], tables.embed_backbone(expected_frame))
                else:
                    torch.testing.assert_close(x[0, :count], tables.embed_backbone(prompt[start : start + count]))
                return {"hidden_states": x, "logits": _logits(64, 3 if length == 1 else 21)}
            j = int(name.split("_")[1])
            self.assertEqual("unseen" in inputs, j == 1)
            self.assertEqual(inputs["code_ids"].dtype, torch.int32)
            self.assertEqual(inputs["semantic"].shape, (1, length, 1))
            if length == 256:
                next_rows = prompt[start + 1 : start + 1 + count]
                self.assertTrue(torch.equal(inputs["code_ids"][0, :count], next_rows[:, j]))
                self.assertTrue(torch.equal(inputs["semantic"][0, :count, 0], tables.is_semantic(next_rows[:, 0])))
                if j == 1:
                    torch.testing.assert_close(
                        inputs["unseen"][0, :count], tables.unseen(prompt[start : start + count])
                    )
                return {"hidden_states": x}
            if start == 257:
                self.assertEqual(int(inputs["code_ids"]), int(expected_frame[0, j]))
                self.assertEqual(int(inputs["semantic"]), 1)
                if j == 1:
                    torch.testing.assert_close(x[0], tables.text[[3]])
                    self.assertFalse(inputs["unseen"].any())
            else:
                self.assertEqual(start, 258)
                self.assertFalse(inputs["semantic"].any())
                if j == 1:
                    torch.testing.assert_close(inputs["unseen"][0], tables.unseen(expected_frame))
            return {"hidden_states": x, "logits": _logits(32, j)}

        rows, reason = Drama3Generation(tables, run, context_length=512).generate(
            prompt, max_new_tokens=4, sampling=Sampling(top_k=1)
        )
        self.assertEqual(reason, "eos")
        self.assertTrue(torch.equal(rows, expected_frame))
        self.assertEqual([c[1:] for c in calls if c[0] == "llm"], [(0, 256, 256), (256, 2, 256), (258, 1, 1)])
        for j in range(1, 10):
            self.assertEqual(
                [c[1:] for c in calls if c[0] == f"mtp_{j}"],
                [
                    (0, 256, 256),
                    (256, 1, 256),
                    (257, 1, 1),
                    (258, 1, 1),
                ],
            )

    def test_single_prompt_row_never_prefills_tower(self):
        def run(component, inputs):
            x = inputs["hidden"]
            if component == "llm":
                self.assertEqual(x.shape[1], 256)
                return {"hidden_states": x, "logits": _logits(64, main)}
            self.assertEqual(x.shape[1], 1)
            return {"hidden_states": x, "logits": _logits(32, 4)}

        for main, reason, count in [(3, "eos", 0), (20, "length", 1)]:
            with self.subTest(main=main):
                model = Drama3Generation(_tables(), run, context_length=256)
                rows, stop = model.generate(torch.zeros(1, 11, dtype=torch.int32), max_new_tokens=1)
                self.assertEqual(stop, reason)
                self.assertEqual(rows.shape, (count, 11))

    def test_reference_epsilon_and_temperature_order(self):
        # With 4097 equal candidates each probability is below 1e-3. Stable sorting retains EOS.
        candidates = torch.tensor([3, *range(16, 4112)])
        scores = torch.zeros(4112)
        history = torch.empty(0, dtype=torch.long)
        gen = torch.Generator().manual_seed(72)
        default = Sampling(reference_sampling="argmax", top_k=0, top_p=1)
        self.assertEqual(default.main(scores, candidates, history, 3, generator=gen), 3)
        uncapped = Sampling(reference_sampling="argmax", top_k=0, top_p=1, epsilon_cutoff=0)
        self.assertTrue(any(uncapped.main(scores, candidates, history, 3, generator=gen) != 3 for _ in range(4)))
        # Sharpening before top-p eliminates the second column. The epsilon cutoff applies only to main IDs.
        logits = torch.tensor([0.5, 0.3, 0.2]).log()
        sharp = Sampling(temperature=0.25, top_p=0.85)
        self.assertTrue(all(sharp.residual(logits, generator=gen) == 0 for _ in range(20)))
        residual = Sampling(temperature=1, top_p=1, top_k=0, reference_sampling="ras", epsilon_cutoff=0.99)
        self.assertEqual(set(residual.residual(logits, generator=gen) for _ in range(64)), {0, 1, 2})
