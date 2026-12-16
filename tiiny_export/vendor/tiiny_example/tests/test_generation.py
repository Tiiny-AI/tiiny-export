import unittest

import torch

from tiiny_example.common.sampler import Sampler


class SamplingTests(unittest.TestCase):
    def test_zero_temperature(self):
        sampler = Sampler(temperature=0, repetition_penalty=2.0)
        scores = torch.tensor([3.0, 2.0])
        self.assertEqual(sampler(scores.clone()).item(), 0)
        self.assertEqual(sampler(scores.clone()).item(), 1)
        sampler.reset()
        self.assertEqual(sampler(scores.clone()).item(), 0)

    def test_presence_and_frequency_penalties(self):
        prompt = torch.tensor([[0, 0, 1]], dtype=torch.long)
        scores = torch.tensor([4.0, 3.5, 2.0])

        # Presence penalty subtracts 2.5 once from both 0 and 1 -> [1.5, 1.0, 2.0] -> token 2 wins
        pres = Sampler(temperature=0, presence_penalty=2.5)
        self.assertEqual(pres(scores, prompt).item(), 2)

        # Frequency penalty subtracts 1.0 * count -> [2.0, 2.5, 2.0] -> token 1 wins
        freq = Sampler(temperature=0, frequency_penalty=1.0)
        self.assertEqual(freq(scores, prompt).item(), 1)
        # Next step: token 1 now has count 2 -> [2.0, 1.5, 2.1] -> token 2 wins
        scores2 = torch.tensor([4.0, 3.5, 2.1])
        self.assertEqual(freq(scores2, prompt).item(), 2)

    def test_min_p_filtering(self):
        # Token 0 has logit 10.0, token 1 has 9.5 (exp(-0.5) ~= 0.606), others have 0.0.
        # With min_p=0.5, only tokens 0 and 1 survive.
        scores = torch.tensor([10.0, 9.5, 0.0, 0.0, 0.0])
        for top_k in (0, 4):
            sampler = Sampler(temperature=1.0, top_k=top_k, top_p=1.0, min_p=0.5, seed=7)
            seen = {sampler(scores).item() for _ in range(40)}
            self.assertEqual(seen, {0, 1})

    def test_seed_reproducibility(self):
        scores = torch.tensor([1.0, 1.2, 0.9, 1.1, 0.8, 1.05])
        s1 = Sampler(temperature=0.8, top_k=4, top_p=0.9, min_p=0.05, seed=12345)
        s2 = Sampler(temperature=0.8, top_k=4, top_p=0.9, min_p=0.05, seed=12345)
        seq1 = [s1(scores).item() for _ in range(12)]
        seq2 = [s2(scores).item() for _ in range(12)]
        self.assertEqual(seq1, seq2)

        s1.reset()
        seq1_again = [s1(scores).item() for _ in range(12)]
        self.assertEqual(seq1, seq1_again)

    def test_fp16_and_fp32_penalties_match_reference(self):
        torch.manual_seed(0)
        prompt = torch.randint(0, 500, (1, 64), dtype=torch.long)
        rep, pres, freq = 1.3, 0.5, 0.2
        for dtype in (torch.float16, torch.float32):
            scores = torch.randn(1, 500, dtype=dtype) * 2.0
            sampler = Sampler(
                temperature=0.0,
                repetition_penalty=rep,
                presence_penalty=pres,
                frequency_penalty=freq,
            )
            counts: dict[int, int] = {}
            for tok in prompt.reshape(-1).tolist():
                counts[tok] = counts.get(tok, 0) + 1
            for _ in range(8):
                ref = scores[0].float().clone()
                for tok, cnt in counts.items():
                    v = ref[tok]
                    v = v * rep if v < 0 else v / rep
                    ref[tok] = v - pres - freq * cnt
                expected = int(ref.argmax().item())
                actual = int(sampler(scores, prompt).item())
                self.assertEqual(actual, expected)
                counts[actual] = counts.get(actual, 0) + 1

    def test_top_p_matches_full_vocab_distribution(self):
        from transformers import TopPLogitsWarper

        torch.manual_seed(0)
        logits = torch.randn(500, dtype=torch.float32)
        p_ref = torch.softmax(TopPLogitsWarper(0.8)(None, logits.unsqueeze(0)), dim=-1)[0]
        support_ref = set(torch.nonzero(p_ref > 0, as_tuple=False).reshape(-1).tolist())

        sampler = Sampler(temperature=1.0, top_k=0, top_p=0.8, seed=42)
        samples = 20000
        emp = torch.zeros_like(p_ref, dtype=torch.float64)
        for _ in range(samples):
            emp[sampler(logits).item()] += 1.0
        emp /= samples

        support_emp = set(torch.nonzero(emp > 0, as_tuple=False).reshape(-1).tolist())
        self.assertEqual(support_emp - support_ref, set())
        self.assertLess(float((emp - p_ref.double()).abs().max().item()), 0.005)


class GenerationTests(unittest.TestCase):
    def test_config(self):
        from tiiny_example.llm.common.generation import GenerationConfig

        for args in (
            {"temperature": -1},
            {"top_k": -1},
            {"top_p": 0},
            {"min_p": -0.1},
            {"min_p": 1.1},
            {"max_new_tokens": 0},
            {"repetition_penalty": 0},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                GenerationConfig(**args)
        with self.assertRaises(ValueError):
            GenerationConfig().token_limit(4, 4)
        self.assertEqual(GenerationConfig().token_limit(3, 4), 1)

    def test_qwen_vl_prefill_ports(self):
        from unittest.mock import MagicMock

        from tiiny_example.llm.qwen3_vl.model import Qwen3VLModel

        model = Qwen3VLModel.__new__(Qwen3VLModel)
        model.context_length, model.prefill_length, model.hidden_size = 8, 2, 4
        session = MagicMock()
        session.run_named.return_value = {"logits": torch.arange(8).reshape(1, 2, 4)}
        features = tuple(torch.full((2, 4), float(i + 1)).half() for i in range(3))
        positions = torch.arange(9).reshape(3, 1, 3)
        logits, _, _ = model._prefill(session, torch.ones(1, 3, 4).half(), positions, [(1, 3, features)])
        self.assertEqual(session.run_named.call_count, 2)
        last = session.run_named.call_args.args[0]
        self.assertEqual(last["past_seq_length"].item(), 2)
        self.assertEqual(last["current_input_length"].item(), 1)
        self.assertEqual(last["height_position_ids"].tolist(), [5, 0])
        for i in range(3):
            self.assertEqual(last[f"deepstack_image_embeds_{i}"][0, :, 0].tolist(), [i + 1, 0])
        self.assertEqual(logits.tolist(), [0, 1, 2, 3])

    def test_minicpm_prefill_ports(self):
        from unittest.mock import MagicMock

        from tiiny_example.ocr.minicpmv4_5.model import MiniCPMV4_5Model

        model = MiniCPMV4_5Model.__new__(MiniCPMV4_5Model)
        model.prefill_length, model.context_length = 2, 8
        model.text_prefill_llm = MagicMock()
        model.text_prefill_llm.run_named.return_value = {"logits": torch.ones(1, 1, 4)}
        model._run_prefill(torch.ones(1, 3, 4).half(), has_images=False)
        call = model.text_prefill_llm.run_named.call_args
        self.assertEqual(set(call.args[0]), {"hidden", "valid", "current"})
        self.assertEqual(call.args[0]["valid"].item(), 2)
        self.assertEqual(call.args[0]["current"].item(), 1)
        self.assertEqual(call.kwargs["outputs"], ("logits",))

    def test_chunked_generation(self):
        from unittest.mock import MagicMock

        from tiiny_example.llm.common.model import LLMModel
        from tiiny_example.llm.gemma4.model import Gemma4Model
        from tiiny_example.llm.gemma4_e.model import Gemma4EModel
        from tiiny_example.llm.minicpmv4_6.model import MiniCPMV4_6Model
        from tiiny_example.llm.nemotron_h.model import NemotronHModel
        from tiiny_example.llm.qwen3_5.model import Qwen3_5Model
        from tiiny_example.llm.sliding_window.model import SlidingLLMModel

        for cls, names in (
            (LLMModel, {"hidden", "valid", "current"}),
            (Gemma4Model, {"hidden", "valid", "current", "attention_mask"}),
            (Gemma4EModel, {"hidden", "valid", "current", "attention_mask", "per_layer_embeddings"}),
            (
                Qwen3_5Model,
                {
                    "hidden",
                    "time_position_ids",
                    "height_position_ids",
                    "width_position_ids",
                    "valid",
                    "current",
                    "linear_mask",
                },
            ),
            (MiniCPMV4_6Model, {"hidden", "position_ids", "valid", "current", "linear_mask"}),
            (NemotronHModel, {"hidden", "past", "current", "linear_mask"}),
            (SlidingLLMModel, {"hidden", "past", "current", "mask"}),
        ):
            with self.subTest(model=cls.__name__):
                model = cls.__new__(cls)
                model.config = {"sliding_window": 4}
                model.context_length = 8
                model.image_span = None
                model.prefill_length = 2
                model.prefill, model.decode = MagicMock(), MagicMock()
                model.reset_state = MagicMock()
                model.embedding_weight = torch.ones(4, 2).half()
                model.per_layer_weight = torch.ones(4, 2).half()
                model.per_layer_shape = (1, 2)
                model.preprocess_prompt = lambda _: torch.tensor([[0, 1, 2]])
                model.eos_ids = {3}
                model.tokenizer = MagicMock()
                model.tokenizer.decode.side_effect = lambda ids, **kwargs: str(ids)
                model.prefill.run_named.return_value = {"logits": torch.tensor([0.0, 1.0, 0.0, 0.0])}
                model.decode.run_named.side_effect = [
                    {"logits": torch.tensor([0.0, 0.0, 1.0, 0.0])},
                    {"logits": torch.tensor([0.0, 0.0, 0.0, 1.0])},
                ]
                text, stats = model.generate("prompt")
                self.assertEqual(text, "[1, 2]")
                self.assertEqual(stats["generated_tokens"], 2)
                self.assertEqual(stats["decode_steps"], 2)
                self.assertEqual(model.prefill.run_named.call_count, 2)
                self.assertEqual(model.decode.run_named.call_count, 2)
                prefill = model.prefill.run_named.call_args.args[0]
                decode = model.decode.run_named.call_args_list[0].args[0]
                past = "past" if cls in (SlidingLLMModel, NemotronHModel) else "valid"
                self.assertEqual(set(prefill), names)
                self.assertEqual(set(decode), names)
                self.assertEqual(prefill[past].item(), 2)
                self.assertEqual(decode[past].item(), 3)
                self.assertEqual(prefill["current"].item(), 1)
                self.assertEqual(decode["current"].item(), 1)
                self.assertEqual(model.prefill.run_named.call_args.kwargs["outputs"], ("logits",))
                if cls in (MiniCPMV4_6Model, Qwen3_5Model, NemotronHModel):
                    torch.testing.assert_close(prefill["linear_mask"], torch.tensor([[1.0, 0.0]]).half())
                    torch.testing.assert_close(decode["linear_mask"], torch.ones(1, 1).half())
                if cls in (Gemma4Model, Gemma4EModel, SlidingLLMModel):
                    mask = prefill["mask" if cls is SlidingLLMModel else "attention_mask"]
                    self.assertEqual(mask[0, 0, 0, 2], 0)
                    self.assertEqual(mask[0, 0, 0, 3], torch.finfo(torch.float16).min)
                if cls is Gemma4EModel:
                    self.assertIn("per_layer_embeddings", prefill)
                    self.assertIn("per_layer_embeddings", decode)
                if cls is Qwen3_5Model:
                    for axis in ("time_position_ids", "height_position_ids", "width_position_ids"):
                        self.assertEqual(prefill[axis].tolist(), [2, 0])
                        self.assertEqual(decode[axis].tolist(), [3])
                model.decode.run_named.reset_mock()
                for eos, expected in (({3}, 1), ({1}, 0)):
                    model.eos_ids = eos
                    _, stats = model.generate("prompt", max_new_tokens=1)
                    self.assertEqual(stats["generated_tokens"], expected)
                    self.assertEqual(stats["decode_tps"], 0)
                    model.decode.run_named.assert_not_called()


class TokenizerTests(unittest.TestCase):
    def test_fallback_uses_declared_backend(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from transformers import AutoTokenizer, TokenizersBackend

        from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir

        with (
            TemporaryDirectory() as tmp,
            patch.object(AutoTokenizer, "from_pretrained", side_effect=OSError("missing file")),
            patch.object(TokenizersBackend, "from_pretrained") as load,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(OSError, "missing file"):
                build_tokenizer_from_dir(root)
            (root / "tokenizer.json").write_text("{}")
            (root / "tokenizer_config.json").write_text('{"tokenizer_class":"TokenizersBackend"}')
            self.assertIs(build_tokenizer_from_dir(root), load.return_value)
            load.assert_called_once_with(root, local_files_only=True)
