"""Multi-image (multi-page) inference for Unlimited-OCR.

All multi-image logic lives in this one file; ``model.py`` keeps serving the
single-image runtime untouched.  Subclassing is enough to keep it that way
because the single-image pipeline reaches vision through ``self.encode_image``
and ``self.pack_image_embeddings``, so overriding those two members reroutes
the whole path:

    generate_from_prepared          (inherited, unchanged)
      -> prepare_inputs_embeds      (inherited, unchanged)
           -> self.encode_image     (overridden here)
           -> self.pack_image_embeddings  (overridden here)

The layout follows the reference implementation's ``infer_multi``
(``modeling_unlimitedocr.py`` from PaddlePaddle/Unlimited-OCR):

* The prompt still carries **one** ``<image>`` token.  Every image's token block
  is concatenated at that single position, in list order.
* Each image costs a fixed **273** tokens -- 256 global patches laid out on a
  16x16 grid, 16 row newlines, and 1 trailing separator.  No crop, so the cost
  does not depend on the image's size or content.
* Images are padded to the global view size and stacked on a batch axis; the
  local-crop tensor is a zeros dummy, which is what the reference uses to select
  its multi-image branch.

Two consequences worth remembering:

* **Crop mode is not available.**  The reference states the same
  ("Multi-image inference. Does NOT support crop mode.").  Every page is squeezed
  into a single global view, so dense small text will lose detail.
* **Cost is linear in the page count.**  The global graph is fixed at batch 1,
  so N pages means N encoder passes.

Usage:
    python -m tiiny_example.ocr.unlimited_ocr.multi_image_demo \
        --model-dir /path/to/Unlimited-OCR \
        --image-path page1.png page2.png page3.png \
        --prompt "<image>Multi page parsing." --max-new-tokens 2048
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from PIL import Image, ImageOps

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.ocr.unlimited_ocr.image_processor import image_transform
from tiiny_example.ocr.unlimited_ocr.model import (
    UnlimitedOCRModel,
    UnlimitedOCRPreparedInputs,
    process_image_with_refs,
    re_match,
    text_encode,
)


logger = get_logger(__name__)


# Reference default.  The model emits this literal text (it is NOT a special
# token) between consecutive pages, which is what makes per-page results
# separable after the fact.
PAGE_MARKER = "<PAGE>"


@dataclass
class MultiImagePreparedInputs(UnlimitedOCRPreparedInputs):
    """Single-image inputs plus the per-page source images.

    ``page_images[i]`` is the RGB image whose token block starts at the image
    placeholder position ``i * per_image_tokens``.  Box rendering needs them
    because crop boxes are normalised to each page's own size.
    """

    page_images: Optional[list] = None


class UnlimitedOCRMultiImageModel(UnlimitedOCRModel):
    """Runs N images through one prefill by concatenating their token blocks."""

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    def prepare_multi_inputs(
        self,
        prompt: str,
        image_files: list,
        max_image_tokens: Optional[int] = None,
    ) -> MultiImagePreparedInputs:
        """Tokenise ``prompt`` with every image spliced into its single ``<image>``.

        The token stream is laid out exactly like the single-image path so the
        two share a graph contract: text, then image blocks in list order, then
        text.  Only the number of blocks differs.
        """
        if not image_files:
            raise ValueError("image_files must be a non-empty list for multi-image inference")
        if not self.vision_enabled:
            raise ValueError("This export config does not enable vision")

        prompt = prompt.strip()
        if self.image_token not in prompt:
            raise ValueError(f"Prompt must contain {self.image_token!r}")
        text_splits = prompt.split(self.image_token)
        if len(text_splits) != 2:
            raise ValueError(
                f"Multi-image prompts carry exactly one {self.image_token!r} placeholder "
                f"(all images splice into it), but found {len(text_splits) - 1}"
            )

        per_image_tokens = self._image_token_count((1, 1))
        budget = self._resolve_image_budget(prompt, max_image_tokens)
        max_pages = budget // per_image_tokens
        if len(image_files) > max_pages:
            raise ValueError(
                f"{len(image_files)} images need {len(image_files) * per_image_tokens} tokens "
                f"but only {budget} are available in context {self.context_length}; at "
                f"{per_image_tokens} tokens per page this export fits {max_pages}. Split the "
                f"document into batches, or use a graph exported with a larger context_length"
            )

        # Every page becomes one global view: pad to the graph's fixed input size
        # with the same grey the single-image path uses, then normalise.
        pages = []
        page_images = []
        for image_file in image_files:
            image = Image.open(image_file)
            image = image.convert("RGB")
            padded = ImageOps.pad(image, (self.global_image_size, self.global_image_size), color=(127, 127, 127))
            pages.append(image_transform(padded).to(torch.float32))
            page_images.append(image)

        grid_h, grid_w = self.global_grid
        block = ([self.image_token_id] * grid_w + [self.image_token_id]) * grid_h
        block += [self.image_token_id]
        if len(block) != per_image_tokens:
            raise RuntimeError(
                f"per-image block is {len(block)} tokens but the budget was computed at "
                f"{per_image_tokens}; the two layouts must agree or every offset past the "
                f"first image is wrong"
            )

        tokenized_str = []
        images_seq_mask = []

        leading = text_encode(self.tokenizer, text_splits[0], bos=False, eos=False)
        tokenized_str += leading
        images_seq_mask += [False] * len(leading)

        for _ in image_files:
            tokenized_str += block
            images_seq_mask += [True] * len(block)

        trailing = text_encode(self.tokenizer, text_splits[-1], bos=False, eos=False)
        tokenized_str += trailing
        images_seq_mask += [False] * len(trailing)

        tokenized_str = [0] + tokenized_str
        images_seq_mask = [False] + images_seq_mask

        logger.info(
            f"Multi-image: {len(image_files)} pages x {per_image_tokens} tokens = "
            f"{len(image_files) * per_image_tokens} image tokens, "
            f"{len(tokenized_str)} total (context {self.context_length})"
        )

        return MultiImagePreparedInputs(
            input_ids=torch.tensor(tokenized_str, dtype=torch.long).unsqueeze(0),
            images_seq_mask=torch.tensor(images_seq_mask, dtype=torch.bool).unsqueeze(0),
            # Local crops are unused in multi-image mode; the zeros dummy mirrors
            # the reference's `dummy_crop`.
            images_crop=torch.zeros((1, 3, self.local_image_size, self.local_image_size), dtype=torch.float32),
            images_ori=torch.stack(pages, dim=0),
            images_spatial_crop=torch.tensor([[1, 1]] * len(image_files), dtype=torch.long),
            original_image=None,
            page_images=page_images,
        )

    # ------------------------------------------------------------------
    # Vision -- both overrides change the batch convention, so they must
    # stay in step: encode_image returns per-image lists, and
    # pack_image_embeddings consumes them.
    # ------------------------------------------------------------------

    def encode_image(self, prepared: MultiImagePreparedInputs):
        """Encode each page separately, returning ``(globals, locals)`` lists.

        The global SAM graph is exported at batch 1, so a stacked batch cannot
        be pushed through it.  Each page is handed to the inherited single-image
        implementation, which keeps exactly one copy of the vision logic and
        means a fix there applies here too.
        """
        if not hasattr(self, "_profile_timings"):
            self._profile_timings = {"sam": 0.0, "clip": 0.0, "text": 0.0}

        per_image_globals = []
        per_image_locals = []
        for index in range(prepared.images_ori.shape[0]):
            single = MultiImagePreparedInputs(
                input_ids=prepared.input_ids,
                images_seq_mask=prepared.images_seq_mask,
                images_crop=prepared.images_crop,
                images_ori=prepared.images_ori[index : index + 1],
                images_spatial_crop=prepared.images_spatial_crop[index : index + 1],
            )
            global_features, local_features = super().encode_image(single)
            per_image_globals.append(global_features)
            per_image_locals.append(local_features)
        return per_image_globals, per_image_locals

    def pack_image_embeddings(self, per_image_globals, per_image_locals, images_spatial_crop):
        """Concatenate the per-page blocks into one ``273 * N`` embedding run.

        Block order must match token order, and it does: both follow
        ``page_images``.  The inherited ``prepare_inputs_embeds`` then scatters
        this once, exactly as it does for a single image.
        """
        if len(per_image_globals) != len(per_image_locals):
            raise ValueError(
                f"encode_image returned {len(per_image_globals)} global and {len(per_image_locals)} local feature sets"
            )
        blocks = [
            super().pack_image_embeddings(global_features, local_features, images_spatial_crop[index : index + 1])
            for index, (global_features, local_features) in enumerate(zip(per_image_globals, per_image_locals))
        ]
        return torch.cat(blocks, dim=0)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _save_multi_results(self, output: str, prepared: MultiImagePreparedInputs, output_path: str) -> None:
        """Split the generation on ``<PAGE>`` and render each page against its own image.

        Each page's crop boxes are normalised to that page, so the split has to
        line up with ``page_images`` one-for-one.  When it does not, the box
        overlays would silently land on the wrong page, so say so rather than
        producing plausible-looking garbage.
        """
        if not output_path:
            raise ValueError("output_path must be provided when save_results=True")

        pages = prepared.page_images or []
        os.makedirs(output_path, exist_ok=True)
        os.makedirs(os.path.join(output_path, "images"), exist_ok=True)

        if PAGE_MARKER in output:
            chunks = output.split(PAGE_MARKER)[1:]
            if len(chunks) != len(pages):
                logger.warning(
                    f"Model emitted {len(chunks)} {PAGE_MARKER} sections for {len(pages)} pages; "
                    f"box overlays are paired by position and may be misaligned"
                )
        else:
            logger.warning(
                f"No {PAGE_MARKER} in the generation, so per-page splitting is impossible; "
                f"treating the whole output as one block"
            )
            chunks = [output]

        markdown_pages = []
        for page_idx, page_output in enumerate(chunks):
            page_output = page_output.strip()
            if page_idx < len(pages):
                matches_ref, matches_images, matches_other = re_match(page_output)
                prefix = f"page_{page_idx}_"
                result_image = process_image_with_refs(
                    pages[page_idx].copy(), matches_ref, output_path, image_prefix=prefix
                )
                result_image.save(os.path.join(output_path, f"result_with_boxes_{page_idx}.jpg"))
                for idx, a_match_image in enumerate(matches_images):
                    page_output = page_output.replace(a_match_image, f"![](images/{prefix}{idx}.jpg)\n")
                for a_match_other in matches_other:
                    page_output = page_output.replace(a_match_other, "")
            markdown_pages.append(page_output)

        markdown_output = f"{PAGE_MARKER}\n" + f"\n{PAGE_MARKER}\n".join(markdown_pages)
        markdown_output = (
            markdown_output.replace("\\coloneqq", ":=")
            .replace("\\eqqcolon", "=:")
            .replace("<｜/constrain｜>", "")
            .replace("<｜constrain｜>", "")
        )
        with open(os.path.join(output_path, "result.md"), "w", encoding="utf-8") as afile:
            afile.write(markdown_output)

    @torch.inference_mode()
    def infer_multi(
        self,
        prompt: str = "<image>Multi page parsing.",
        image_files: Optional[list] = None,
        output_path: str = "",
        save_results: bool = True,
        max_out_len: int = -1,
        sampler: Optional[Sampler] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        max_image_tokens: Optional[int] = None,
    ) -> str:
        prepared = self.prepare_multi_inputs(
            prompt=prompt,
            image_files=image_files,
            max_image_tokens=max_image_tokens,
        )
        output = self.generate_from_prepared(
            prepared,
            max_out_len=max_out_len,
            sampler=sampler,
            stream_callback=stream_callback,
        )
        if save_results:
            self._save_multi_results(output, prepared, output_path)
        return output


def pdf_to_images(pdf_path: str, dpi: int = 300) -> list:
    """Render every PDF page to a PNG and return the paths in page order."""
    import tempfile

    import fitz

    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="unlimited_multi_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    for index, page in enumerate(doc):
        out = os.path.join(tmp_dir, f"page_{index + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out)
        paths.append(out)
    doc.close()
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Unlimited-OCR multi-image / multi-page parsing")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument(
        "--image-path",
        nargs="+",
        required=True,
        help="One or more image paths, or a single PDF (page order is preserved)",
    )
    parser.add_argument("--prompt", default="<image>Multi page parsing.", help="Prompt text")
    parser.add_argument("--output", default=None, help="Optional output directory to save result.md and overlays")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=-1,
        help="Maximum generated tokens (-1 uses remaining context)",
    )
    parser.add_argument(
        "--max-image-tokens",
        type=int,
        default=None,
        help="Cap on total image tokens, on top of the context budget; limits the page count",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature; 0 means greedy")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling; 0 disables")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty")
    parser.add_argument("--stream", action="store_true", help="Stream generated text deltas to stdout")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()

    setup_logging(args.log_level)

    model = UnlimitedOCRMultiImageModel(args.model_dir)
    sampler = None
    if args.temperature > 0 or args.top_k > 0 or args.top_p < 1.0 or args.repetition_penalty != 1.0:
        sampler = Sampler(
            temperature=args.temperature if args.temperature > 0 else 1.0,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )

    image_paths = []
    for path in args.image_path:
        if os.path.splitext(path)[1].lower() == ".pdf":
            image_paths.extend(pdf_to_images(path))
        else:
            image_paths.append(path)
    if len(image_paths) < 2:
        logger.warning(
            "Only %d image resolved; multi-image mode still works but the "
            "single-image runtime (demo.py) is the better fit here",
            len(image_paths),
        )

    def stream_delta(text: str) -> None:
        print(text, end="", flush=True)

    t0 = time.perf_counter()
    output = model.infer_multi(
        prompt=args.prompt,
        image_files=image_paths,
        output_path=args.output or "",
        save_results=bool(args.output),
        max_out_len=args.max_new_tokens,
        sampler=sampler,
        stream_callback=stream_delta if args.stream else None,
        max_image_tokens=args.max_image_tokens,
    )
    elapsed = time.perf_counter() - t0
    if args.stream:
        print()
    else:
        print(output)
    if args.output:
        logger.info("Saved output to %s", args.output)
    logger.info("Completed inference in %.2fs", elapsed)


if __name__ == "__main__":
    main()
