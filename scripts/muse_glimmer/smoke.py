"""Greedy single-turn smoke test for a Muse Craft export on an XH2 host."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoProcessor


def frame_image(image, size):
    # Preserve the aspect ratio and fill the unused area near normalized zero.
    return ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (size, size), color=(128, 128, 128))


def prepare_messages(processor, messages):
    encoded = processor.apply_chat_template(
        messages,
        reasoning_effort="low",
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    # Complete the same direct answer header that the template uses for assistant history.
    ids = encoded["input_ids"]
    suffix = processor.tokenizer.encode(" to=user<|message|>", add_special_tokens=False)
    ids = torch.cat((ids, ids.new_tensor([suffix])), dim=1)
    if "pixel_values" not in encoded:
        return ids, None
    pixels = encoded["pixel_values"]
    if encoded["image_grid_thw"].tolist() != [[1, 32, 32]] or tuple(pixels.shape) != (1024, 1176):
        raise ValueError("Expected one 32 by 32 Muse patch grid")
    return ids, F.pad(pixels.half(), (0, 40))[None].contiguous()


def prepare_prompt(processor, prompt, image=None, *, image_size=448):
    content = [{"type": "text", "text": prompt}]
    if image is not None:
        content.insert(0, {"type": "image", "image": frame_image(image, image_size)})
    return prepare_messages(processor, [{"role": "user", "content": content}])


def assemble_embeddings(ids, table, image_token_id, projected=None):
    slots = ids == image_token_id
    if int(slots.sum()) != (256 if projected is not None else 0):
        raise ValueError("Image placeholder count does not match input")
    embeddings = F.embedding(ids, table)
    if projected is not None:
        if tuple(projected.shape) != (1, 256, table.shape[1]):
            raise ValueError("Incorrect Muse image projection shape")
        embeddings[slots] = projected[0].to(embeddings.dtype)
    return embeddings


def open_vision(model):
    cfg = model.config
    return model.open_session(
        model.model_dir / cfg["vision_path"], ports_path=model.model_dir / cfg["vision_ports_path"]
    )


def prefill_prompt(model, vision, ids, pixels, image_token_id):
    length = ids.shape[1]
    projected = None
    if pixels is not None:
        projected = vision.run_named({"pixel_values": pixels}, outputs=("image_embeds",))["image_embeds"]
    embedded = assemble_embeddings(ids, model.embedding_weight, image_token_id, projected)

    def step(session, hidden, past, current):
        inputs = {
            "hidden": hidden,
            "past": torch.tensor([past], dtype=torch.int32),
            "current": torch.tensor([current], dtype=torch.int32),
            "mask": model._attention_mask(hidden.shape[1], past),
        }
        return session.run_named(inputs, outputs=("logits",))["logits"]

    def decode(token, past):
        return step(model.decode, model.embedding_weight[token].view(1, 1, -1), past, 1)

    width = model.prefill_length
    for past in range(0, length, width):
        x = embedded[:, past : past + width]
        # Some 64-aligned contexts end partway through a 256-row RoPE slice.
        if past + width > model.context_length:
            for offset in range(x.shape[1]):
                logits = step(model.decode, x[:, offset : offset + 1], past + offset, 1)
        else:
            logits = step(model.prefill, F.pad(x, (0, 0, 0, width - x.shape[1])), past, x.shape[1])
    return logits, decode


@torch.inference_mode()
def run(model_dir, prompt, image, max_tokens, *, use_draft=False):
    if use_draft and image is not None:
        raise ValueError("--dflash2 applies to text requests only")
    from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens
    from tiiny_example.llm.sliding_window.model import SlidingLLMModel

    with SlidingLLMModel(model_dir) as model:
        cfg = model.config
        draft = None
        if use_draft:
            from .dflash import DFlash

            if "dflash2" not in cfg:
                raise ValueError("Export with --dflash2 DIR before enabling the draft path")
            draft = DFlash(model)
        tokenizer_dir = model.model_dir / cfg["tokenizer_dir"]
        processor = AutoProcessor.from_pretrained(tokenizer_dir, local_files_only=True)
        image_token_id = json.loads((tokenizer_dir / "config.json").read_text())["image_token_id"]
        start = time.perf_counter()
        ids, pixels = prepare_prompt(processor, prompt, image, image_size=cfg["image_size"])
        length = ids.shape[1]
        limit = GenerationConfig(max_new_tokens=max_tokens).token_limit(length, model.context_length)
        vision = open_vision(model) if pixels is not None else None
        prefill = time.perf_counter()
        if draft is not None:
            if (ids == image_token_id).any():
                raise ValueError("Unexpected image placeholder in a text request")
            logits = draft.prefill(ids)
            begin = time.perf_counter()
            tokens = list(draft.tokens(ids, logits, limit))
            elapsed = time.perf_counter() - begin
            return model.tokenizer.decode(tokens, skip_special_tokens=True), {
                "prompt_tokens": length,
                "generated_tokens": len(tokens),
                "prefill_seconds": begin - prefill,
                "decode_seconds": elapsed,
                "decode_tps": max(0, len(tokens) - 1) / elapsed if elapsed else 0.0,
                "total_seconds": time.perf_counter() - start,
            }
        model.prefill.reset_caches()
        logits, decode = prefill_prompt(model, vision, ids, pixels, image_token_id)
        return generate_tokens(
            logits,
            decode,
            prompt_ids=ids,
            input_length=length,
            limit=limit,
            sampler=None,
            eos_ids=model.eos_ids,
            tokenizer=model.tokenizer,
            prefill_seconds=time.perf_counter() - prefill,
            total_start=start,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--dflash2", action="store_true", help="Use DFlash-2 for text requests")
    args = parser.parse_args()
    if args.image and args.dflash2:
        parser.error("--dflash2 applies to text requests only")
    if args.image:
        with Image.open(args.image) as input_image:
            result = run(args.model_dir, args.prompt, input_image, args.max_tokens)
    else:
        result = run(args.model_dir, args.prompt, None, args.max_tokens, use_draft=args.dflash2)
    print(result[0])
    print(json.dumps(result[1], indent=2))
