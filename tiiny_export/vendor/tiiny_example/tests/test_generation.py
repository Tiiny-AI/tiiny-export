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


class GenerationTests(unittest.TestCase):
    def test_config(self):
        from tiiny_example.llm.common.generation import GenerationConfig

        for args in (
            {"temperature": -1},
            {"top_k": -1},
            {"top_p": 0},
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
