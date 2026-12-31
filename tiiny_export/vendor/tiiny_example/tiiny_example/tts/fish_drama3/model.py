"""Fish Audio Drama 3 generation, reference prompts and XH2 device sessions."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import wave
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import Tensor
from torch.nn import functional as F

from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.llm.common.cache import load_attention_pair
from tiiny_example.tts.common.audio import load_wav


RAS_WINDOW = 16
RESIDUAL_CODEBOOK_SIZE = 1024


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_k: int = 30
    top_p: float = 0.7
    reference_sampling: Literal["argmax", "ras"] | None = None
    epsilon_cutoff: float | None = None

    def __post_init__(self) -> None:
        if self.reference_sampling not in (None, "argmax", "ras"):
            raise ValueError("reference_sampling must be None, 'argmax' or 'ras'")
        if not 0 < self.temperature < 2 or not 0 < self.top_p <= 1:
            raise ValueError("expected temperature in (0, 2) and top_p in (0, 1]")
        if type(self.top_k) is not int or (self.top_k < 1 and self.reference_sampling is None):
            raise ValueError("top_k must be an integer and positive for default sampling")
        if self.epsilon_cutoff is not None and not 0 <= self.epsilon_cutoff < 1:
            raise ValueError("epsilon_cutoff must be in [0, 1)")
        if self.reference_sampling is None and self.epsilon_cutoff:
            raise ValueError("epsilon_cutoff requires reference sampling")

    def _draw(
        self, logits: Tensor, generator: torch.Generator | None, *, retry: bool = False, residual: bool = False
    ) -> int:
        # Unlike S2-Pro, temperature changes both the ranking probabilities and the nucleus cutoff.
        temperature, top_k, top_p = (1.0, 30, 0.95) if retry else (self.temperature, self.top_k, self.top_p)
        reference = self.reference_sampling is not None
        scores, ids = torch.sort(logits.float() / max(temperature, 1e-5), descending=True, stable=reference)
        probabilities = scores.softmax(-1)
        keep = probabilities.cumsum(-1) <= top_p
        if reference and top_p == 1:
            keep.fill_(True)
        if top_k > 0:
            keep[top_k:] = False
        if reference and not residual and not retry:
            epsilon = 1e-3 if self.epsilon_cutoff is None else self.epsilon_cutoff
            keep &= probabilities >= epsilon
        if reference and residual:
            # Rank all 4096 logits first. Always retain the best codec-legal ID.
            legal = ids < RESIDUAL_CODEBOOK_SIZE
            keep &= legal
            keep[legal.int().argmax()] = True
        else:
            keep[0] = True
        weights = scores.masked_fill(~keep, -torch.inf).softmax(-1)
        noise = torch.empty_like(weights).exponential_(generator=generator)
        return int(ids[(weights / noise).argmax()])

    def main(
        self,
        logits: Tensor,
        candidates: Tensor,
        history: Tensor,
        eos_id: int,
        *,
        generator: torch.Generator | None = None,
    ) -> int:
        """Return the global main token ID, with prompt and generated IDs in the same history."""
        scores = logits.reshape(-1)[candidates]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite Drama 3 semantic logits")
        first = int(candidates[self._draw(scores, generator)])
        # Fish draws the alternate even when the first draw wins. Preserve RNG order for later codebooks.
        if self.reference_sampling == "argmax":
            retry = int(candidates[scores.float().argmax()])
        else:
            retry = int(candidates[self._draw(scores, generator, retry=True)])
        repeated = (history[-RAS_WINDOW:] == first).any()
        if repeated and (self.reference_sampling is not None or first != eos_id):
            return retry
        return first

    def residual(self, logits: Tensor, *, generator: torch.Generator | None = None) -> int:
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite Drama 3 residual logits")
        return self._draw(logits.reshape(-1), generator, residual=True)


# As in the S2-Pro runtime, the caller owns device sessions and their persistent caches.
RunGraph = Callable[[str, dict[str, Tensor]], dict[str, Tensor]]
PREFILL = 256
NUM_CODEBOOKS = 10


class CodebookEmbedding:
    """The text table and the combined, offset-indexed audio table are shared by all frames."""

    def __init__(
        self,
        text: Tensor,
        codebooks: Tensor,
        *,
        semantic_start_token_id: int,
        semantic_end_token_id: int,
        eos_token_id: int,
    ) -> None:
        start, end = semantic_start_token_id, semantic_end_token_id
        if text.ndim != 2 or not 0 <= start <= end < text.shape[0] or not 0 <= eos_token_id < text.shape[0]:
            raise ValueError("invalid Drama 3 vocabulary or semantic token range")
        if start <= eos_token_id <= end:
            raise ValueError("EOS must be outside the semantic token range")
        self.size = end - start + 1
        if codebooks.shape != (NUM_CODEBOOKS * self.size, text.shape[1]):
            raise ValueError("expected ten codebooks with the backbone hidden width")
        if (
            not text.is_floating_point()
            or text.dtype != codebooks.dtype
            or text.device.type != "cpu"
            or codebooks.device.type != "cpu"
        ):
            raise ValueError("expected CPU embedding tables of the same floating dtype")
        self.text = text
        self.codebooks = codebooks
        self.start, self.end, self.eos_id = start, end, eos_token_id
        self.candidates = torch.tensor([eos_token_id, *range(start, end + 1)]).sort().values
        self.offsets = torch.arange(NUM_CODEBOOKS) * self.size

    @classmethod
    def from_files(cls, config: Path, token_embedding: Path, codebook_embeddings: Path) -> CodebookEmbedding:
        """Read the source token IDs and just the two safetensors lookup assets."""
        cfg = json.loads(config.read_text(encoding="utf-8"))
        audio = cfg["audio_decoder_config"]
        if audio["vq_backbone_codebooks"] != 1 or audio["vq_feature_placement"] != "backbone_partial":
            raise ValueError("expected Drama 3 backbone_partial with c1 in the backbone")
        text = load_file(token_embedding)["weight"]
        codes = load_file(codebook_embeddings)["weight"]
        if text.shape != (cfg["text_config"]["vocab_size"], audio["dim"]) or audio["num_codebooks"] != NUM_CODEBOOKS:
            raise ValueError("embedding geometry does not match Drama 3 config")
        if audio["vocab_size"] != cfg["semantic_end_token_id"] - cfg["semantic_start_token_id"] + 1:
            raise ValueError("codebook vocabulary does not match the semantic band")
        return cls(
            text,
            codes,
            semantic_start_token_id=cfg["semantic_start_token_id"],
            semantic_end_token_id=cfg["semantic_end_token_id"],
            eos_token_id=cfg["eos_token_id"],
        )

    def is_semantic(self, ids: Tensor) -> Tensor:
        return (ids >= self.start) & (ids <= self.end)

    def validate_prompt(self, prompt: Tensor) -> None:
        if prompt.ndim != 2 or prompt.shape[1] != NUM_CODEBOOKS + 1 or not 1 <= len(prompt) <= 8192:
            raise ValueError("expected 1..8192 prompt rows of [main, c0, ..., c9]")
        if prompt.device.type != "cpu" or prompt.dtype not in (torch.int32, torch.int64):
            raise ValueError("prompt must contain CPU int32 or int64 IDs")
        main = prompt[:, 0]
        if (main < 0).any() or (main >= len(self.text)).any():
            raise ValueError("main token ID outside the vocabulary")
        if (prompt[:, 1:] < 0).any() or (prompt[:, 1:] >= self.size).any():
            raise ValueError("codebook index out of range")
        if (self.is_semantic(main) & (main - self.start != prompt[:, 1])).any():
            raise ValueError("semantic token and c0 disagree")

    def embed_backbone(self, frames: Tensor) -> Tensor:
        """Fuse c1 only. The main token already identifies c0."""
        main = frames[:, 0]
        text = self.text[main]
        c1 = self.codebooks[self.offsets[1] + frames[:, 2]]
        return torch.where(self.is_semantic(main)[:, None], (text + c1) / math.sqrt(2), text)

    def unseen(self, frames: Tensor) -> Tensor:
        """The first shared layer alone receives the current frame's c2..c9 sum."""
        ids = frames[:, 3:] + self.offsets[2:]
        extra = F.embedding_bag(ids, self.codebooks, mode="sum")
        return torch.where(self.is_semantic(frames[:, 0])[:, None], extra, 0.0)


def _lengths(start: int, count: int, length: int) -> dict[str, Tensor]:
    positions = torch.arange(start, start + length, dtype=torch.int32)
    positions[count:] = 0
    return {
        "position_ids": positions,
        "valid": torch.tensor([start], dtype=torch.int32),
        "current": torch.tensor([count], dtype=torch.int32),
    }


def _block(rows: Tensor, length: int) -> Tensor:
    if len(rows) == length:
        return rows.unsqueeze(0).contiguous()
    block = rows.new_zeros((1, length, *rows.shape[1:]))
    block[0, : len(rows)] = rows
    return block


class Drama3Generation:
    """Drive one prompt with a callback that maps (component, named inputs) to named graph outputs."""

    def __init__(self, embeddings: CodebookEmbedding, run: RunGraph, *, context_length: int) -> None:
        self.embeddings = embeddings
        self.run = run
        self.context_length = context_length

    def _backbone(self, frames: Tensor, start: int, length: int) -> dict[str, Tensor]:
        hidden = _block(self.embeddings.embed_backbone(frames), length)
        return self.run(
            "llm",
            {
                "hidden": hidden,
                **_lengths(start, len(frames), length),
                "linear_mask": (torch.arange(length) < len(frames)).to(hidden.dtype)[None],
            },
        )

    def _tower(
        self,
        hidden: Tensor,
        frames: Tensor,
        labels: Tensor,
        start: int,
        sampling: Sampling | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        # Prefill consumes known labels. Decode fills the next frame one codebook at a time.
        length = hidden.shape[1]
        lengths = _lengths(start, len(frames), length)
        semantic = _block(self.embeddings.is_semantic(labels[:, 0])[:, None].to(hidden.dtype), length)
        for j in range(1, NUM_CODEBOOKS):
            inputs = {
                "hidden": hidden,
                "code_ids": _block(labels[:, j].int(), length),
                "semantic": semantic,
                **lengths,
            }
            if j == 1:
                inputs["unseen"] = _block(self.embeddings.unseen(frames), length)
            outputs = self.run(f"mtp_{j}", inputs)
            hidden = outputs["hidden_states"]
            if sampling is not None:
                logits = outputs["logits"]
                if logits.numel() != self.embeddings.size:
                    raise ValueError(f"unexpected mtp_{j} vocabulary size")
                labels[0, j + 1] = sampling.residual(logits, generator=generator)

    @torch.inference_mode()
    def generate(
        self,
        prompt: Tensor,
        *,
        max_new_tokens: int,
        sampling: Sampling = Sampling(),
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Literal["eos", "length"]]:
        """Start with reset graph caches. Return only new [T,11] rows, excluding EOS and padding."""
        tables = self.embeddings
        tables.validate_prompt(prompt)
        size = len(prompt)
        if max_new_tokens < 1 or size + max_new_tokens > self.context_length:
            raise ValueError("frame budget does not fit the context")
        frames = torch.zeros((size + max_new_tokens, NUM_CODEBOOKS + 1), dtype=torch.long)
        frames[:size] = prompt

        for start in range(0, size, PREFILL):
            end = min(start + PREFILL, size)
            outputs = self._backbone(frames[start:end], start, PREFILL)
            states = outputs["hidden_states"]
            # At a block boundary the last label is the first row of the next block.
            paired = min(end, size - 1)
            if paired > start:
                self._tower(states, frames[start:paired], frames[start + 1 : paired + 1], start)
        hidden = states[:, end - start - 1 : end - start].contiguous()
        for step in range(max_new_tokens):
            p = size - 1 + step
            logits = outputs["logits"]
            if logits.numel() != len(tables.text):
                raise ValueError("unexpected backbone vocabulary size")
            main = sampling.main(logits, tables.candidates, frames[: p + 1, 0], tables.eos_id, generator=generator)
            label = frames[p + 1 : p + 2]
            label[0, 0] = main
            label[0, 1] = min(max(main - tables.start, 0), tables.size - 1)
            self._tower(hidden, frames[p : p + 1], label, p, sampling, generator)
            if main == tables.eos_id:
                return frames[size : p + 1].clone(), "eos"
            if step + 1 < max_new_tokens:
                outputs = self._backbone(label, p + 1, 1)
                hidden = outputs["hidden_states"]
        return frames[size:].clone(), "length"


Turn = tuple[str, Tensor]
SPEAKER = re.compile(r"<\|speaker:([0-9]+)\|>")
# Unicode White_Space excludes the four ASCII information separators stripped by str.strip().
SPACE = "\t\n\v\f\r \x85\xa0\u1680" + "".join(map(chr, range(0x2000, 0x200B))) + "\u2028\u2029\u202f\u205f\u3000"
PROTECTED = re.compile(r"<\|[^|>]*\|>|<([A-Za-z][\w-]*)\b[^>]*>.*?</\1>|\[[^\[\]]*\]", re.S)
BREAKS = (
    re.compile(r"(?<!\d)\.|\.(?!\d)|[!?;。！？；…\n]"),
    re.compile(r"[,:，：、]"),
    re.compile(" "),
)
MESSAGE_END = "<|im_end|>\n"
VOICE = "<|im_start|>assistant\n<|voice|>"


def validate_text(text: str) -> None:
    if not text.strip(SPACE):
        raise ValueError("Empty Drama 3 text")
    for token in ("<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:"):
        if token in text:
            raise ValueError(f"Reserved Drama 3 token {token}")
    for marker in re.finditer(r"<\|speaker", text):
        match = SPEAKER.match(text, marker.start())
        if not match or not re.fullmatch(r"[0-9]|1[0-5]", match[1]):
            raise ValueError("Expected a canonical speaker tag from <|speaker:0|> to <|speaker:15|>")


def with_speaker(text: str, speaker: int = 0) -> str:
    validate_text(text)
    if type(speaker) is not int or not 0 <= speaker <= 15:
        raise ValueError("Expected a speaker number from 0 to 15")
    return text if SPEAKER.match(text.lstrip(SPACE)) else f"<|speaker:{speaker}|> {text}"


def _pieces(text: str, limit: int, level: int = 0) -> Iterator[str]:
    # Always split sentences first. Only oversized pieces need the next boundary rule.
    if not text:
        return
    if level and len(text.encode()) <= limit:
        yield text
    elif level == len(BREAKS):
        start = size = 0
        for i, char in enumerate(text):
            width = len(char.encode())
            if size and size + width > limit:
                yield text[start:i]
                start, size = i, 0
            size += width
        yield text[start:]
    else:
        start = 0
        for mark in BREAKS[level].finditer(text):
            yield from _pieces(text[start : mark.end()], limit, level + 1)
            start = mark.end()
        yield from _pieces(text[start:], limit, level + 1)


def _split_body(text: str, limit: int) -> list[str]:
    if not text.strip(SPACE):
        return []
    if len(text.encode()) <= limit:
        return [text]
    pieces = []
    start = 0
    for match in PROTECTED.finditer(text):
        pieces.extend(_pieces(text[start : match.start()], limit))
        pieces.append(match[0])
        start = match.end()
    pieces.extend(_pieces(text[start:], limit))
    chunks = []
    current = ""
    for piece in pieces:
        if current and len((current + piece).encode()) > limit:
            chunks.append(current)
            current = ""
        current += piece
    chunks.append(current)
    return [chunk.strip(SPACE) for chunk in chunks if chunk.strip(SPACE)]


def split_drama3_text(text: str, max_bytes: int = 300, max_speakers: int = 3) -> list[str]:
    parts = SPEAKER.split(text)
    if len(parts) == 1:
        return _split_body(text, max_bytes)
    chunks, batch = [], []
    speakers = set()
    size = 0
    for speaker, body in zip(["0", *parts[1::2]], parts[::2], strict=True):
        for piece in _split_body(body, max_bytes):
            segment = f"<|speaker:{speaker}|> {piece}"
            width = len(segment.encode())
            if batch and (size + width > max_bytes or (speaker not in speakers and len(speakers) >= max_speakers)):
                chunks.append("\n".join(batch))
                batch, speakers, size = [], set(), 0
            batch.append(segment)
            speakers.add(speaker)
            size += width
    if batch:
        chunks.append("\n".join(batch))
    return chunks


class PromptBuilder:
    def __init__(self, tokenizer: Tokenizer, tables: CodebookEmbedding) -> None:
        self.tokenizer = tokenizer
        self.start = tables.start
        self.size = tables.size
        for token, expected in (
            ("<|semantic:0|>", self.start),
            (f"<|semantic:{self.size - 1}|>", tables.end),
            ("<|im_end|>", tables.eos_id),
        ):
            if tokenizer.token_to_id(token) != expected:
                raise ValueError(f"Drama 3 tokenizer/config mismatch for {token}")

    def _text(self, segment: str) -> Tensor:
        # Joining literals before tokenization changes IDs at the seams.
        ids = self.tokenizer.encode(segment).ids
        rows = torch.zeros(len(ids), NUM_CODEBOOKS + 1, dtype=torch.long)
        rows[:, 0] = torch.tensor(ids, dtype=torch.long)
        return rows

    def _audio(self, codes: Tensor) -> Tensor:
        if (
            codes.ndim != 2
            or codes.shape[0] != NUM_CODEBOOKS
            or not codes.shape[1]
            or codes.dtype == torch.bool
            or codes.is_floating_point()
            or codes.is_complex()
        ):
            raise ValueError("Expected integer reference codes [10, frames >= 1]")
        codes = codes.to(device="cpu", dtype=torch.long)
        if codes.min() < 0 or codes.max() >= self.size:
            raise ValueError("Reference code outside the audio vocabulary")
        return torch.cat((codes[:1] + self.start, codes)).T

    def _user(self, text: str) -> Tensor:
        return torch.cat([self._text(s) for s in ("<|im_start|>user\n", with_speaker(text), MESSAGE_END, VOICE)])

    def prepare(self, text: str, references: Sequence[Turn], *, single_chunk: bool, capacity: int) -> PromptSequence:
        """Validate every chunk before starting the first prefill."""
        validate_text(text)
        instruction = "convert the provided text to speech"
        if references:
            instruction += " reference to the following:"
        system = [self._text("<|im_start|>system\n"), self._text(instruction)]
        for i, (transcript, codes) in enumerate(references, 1):
            tagged = with_speaker(transcript)
            body = tagged.lstrip(SPACE)
            tag = SPEAKER.match(body)
            # Move any leading whitespace after the speaker tag in reference transcripts only.
            transcript = tag[0] + tagged[: len(tagged) - len(body)] + body[tag.end() :]
            system.append(self._text(f"\n\n[Reference {i}]\nText: {transcript}\nSpeech: "))
            system.append(self._audio(codes))
        end = self._text(MESSAGE_END)
        prefix = torch.cat([*system, end])
        chunks = [text] if single_chunk else split_drama3_text(text) or [text]
        turns = [self._user(chunk) for chunk in chunks]
        limit = min(8192, capacity - 1)
        for user in turns:
            if len(prefix) + len(user) > limit:
                raise ValueError(f"Drama 3 prompt exceeds {limit} rows without history")

        return PromptSequence(prefix, turns, end, limit, single_chunk)


@dataclass
class PromptSequence:
    prefix: Tensor
    turns: list[Tensor]
    end: Tensor
    limit: int
    single_chunk: bool
    history: list[Tensor] = field(default_factory=list)

    def prompt(self, user: Tensor) -> Tensor:
        # Drop the latest turn first, then the pinned first turn. Never truncate a voice turn.
        available = self.limit - len(self.prefix) - len(user)
        selected = self.history.copy()
        while sum(map(len, selected)) > available:
            selected.pop()
        return torch.cat([self.prefix, *selected, user])

    def push(self, user: Tensor, frames: Tensor) -> None:
        if len(frames):
            self.history = self.history[:1] + [torch.cat((user, frames, self.end))]


def resample(pcm: Tensor, rate: int, target: int) -> Tensor:
    if rate == target:
        return pcm
    from torchaudio.functional import resample as resample_audio

    return resample_audio(pcm, rate, target)


def load_reference(source: Path | bytes, sample_rate: int) -> Tensor:
    if isinstance(source, Path) and source.suffix.lower() == ".wav":
        try:
            pcm, rate = load_wav(source)
        except wave.Error:
            pass  # Float WAV needs libsndfile.
        else:
            return resample(pcm, rate, sample_rate)

    import soundfile as sf

    audio = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        data, rate = sf.read(audio, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError("Unreadable reference audio") from exc
    return resample(torch.from_numpy(data).mean(dim=1), rate, sample_rate)


def _codec_mask(position: int, count: int, chunk: int, window: int, width: int) -> torch.Tensor:
    # The cache compacts physical storage, but valid and the RoPE positions stay absolute.
    start = max(0, position - window + 1)
    q_pos = position + torch.arange(chunk)[:, None]
    k_pos = start + torch.arange(width)[None, :]
    visible = (k_pos <= q_pos) & (k_pos > q_pos - window) & (k_pos < position + count)
    return torch.where(visible, 0.0, -65504.0).half().view(1, 1, chunk, width)


class CodecEncoder:
    """Encode a reference recording, keeping both attention windows and convolution histories on XH2."""

    def __init__(self, owner: SessionOwner, model_dir: Path, cfg: dict) -> None:
        self.chunk_size = int(cfg["encoder_chunk_size"])
        self.dac_window = int(cfg["encoder_window"])
        self.window = int(cfg["codec_window"])
        self.max_positions = int(cfg["encoder_max_positions"])
        self.num_codebooks = int(cfg["num_codebooks"])
        self.semantic_size = int(cfg["semantic_end_token_id"]) - int(cfg["semantic_start_token_id"]) + 1
        self.residual_size = int(cfg["residual_codebook_size"])
        self.hop_length = int(cfg["hop_length"])
        self.sample_rate = int(cfg["sample_rate"])
        self.chunk_samples = self.chunk_size * self.hop_length
        if (self.chunk_size, self.dac_window, self.window) != (64, 512, 128):
            raise ValueError("Incompatible Drama 3 codec encoder configuration")
        if (self.hop_length, self.sample_rate) != (2048, 44100):
            raise ValueError("Expected 2048 samples per frame at 44.1 kHz")
        if (self.num_codebooks, self.semantic_size, self.residual_size) != (10, 4096, 1024):
            raise ValueError("Incompatible Drama 3 codec encoder codebooks")
        if self.max_positions <= 0 or self.max_positions % self.chunk_size:
            raise ValueError("Encoder rotary table must cover a whole number of blocks")

        self.encoder = owner.open_session(
            model_dir / cfg["codec_encoder_path"], ports_path=model_dir / cfg["codec_encoder_ports_path"]
        )
        self.histories = tuple(f"dac_state_{i}" for i in range(18)) + ("downsample_cache_0", "downsample_cache_1")
        self.encoder.require_inputs(("pcm", "dac_attention_mask", "dac_valid", "dac_current"))
        self.encoder.require_inputs(("attention_mask", "valid", "current", *self.histories))
        self.encoder.require_outputs(("codes", *(f"next_{name}" for name in self.histories)))
        if self.encoder.input_shape("pcm") != (1, 1, self.chunk_samples):
            raise ValueError("Unexpected codec encoder waveform length")
        if self.encoder.output_shape("codes") != (1, self.num_codebooks, self.chunk_size):
            raise ValueError("Unexpected codec encoder codebook shape")
        if self.encoder.input_dtype("pcm") != torch.float16 or self.encoder.output_dtype("codes") != torch.int32:
            raise ValueError("Expected FP16 PCM input and INT32 code indices")

        # The waveform transformer runs at four times the quantizer rate.
        self.dac_width = self.encoder.input_shape("dac_attention_mask")[-1]
        self.width = self.encoder.input_shape("attention_mask")[-1]
        if (
            self.encoder.input_shape("dac_attention_mask") != (1, 1, 4 * self.chunk_size, self.dac_width)
            or self.encoder.input_shape("attention_mask") != (1, 1, self.chunk_size, self.width)
            or self.dac_width < self.dac_window - 1 + 4 * self.chunk_size
            or self.width < self.window - 1 + self.chunk_size
        ):
            raise ValueError("Incomplete codec encoder attention window")
        shapes = [tuple(self.encoder.model.get_input_info(port).shape) for port in self.encoder.cache_names]
        if (
            len(shapes) != 24
            or shapes.count((1, 16, self.dac_width, 64)) != 8
            or shapes.count((1, 16, self.width, 64)) != 16
        ):
            raise ValueError("Expected four DAC and eight quantizer K/V pairs")
        self.reset()

    def reset(self) -> None:
        self.encoder.reset_caches()
        for name in self.histories:
            self.encoder.zero_input(name)
        self.position = 0
        self.finished = False

    @torch.inference_mode()
    def step(self, pcm: torch.Tensor) -> torch.Tensor:
        """Append up to 64 frames of normalized mono PCM. Only the final block may be short."""
        if self.finished:
            raise RuntimeError("Reset the codec encoder after a partial final block")
        if pcm.ndim != 1 or not pcm.is_floating_point() or not 1 <= pcm.numel() <= self.chunk_samples:
            raise ValueError(f"Expected 1..{self.chunk_samples} floating point mono samples")
        position = self.position
        count = (pcm.numel() + self.hop_length - 1) // self.hop_length
        if position + count > self.max_positions:
            raise ValueError("Reference audio exceeds the codec encoder rotary table")
        if not torch.isfinite(pcm).all() or pcm.abs().max() > torch.finfo(torch.float16).max:
            raise ValueError("Expected finite PCM samples representable in FP16")
        block = torch.zeros(1, 1, self.chunk_samples, dtype=torch.float16)
        block[0, 0, : pcm.numel()] = pcm
        # The original encoder pads to a whole 2048-sample frame before either attention stack.
        outputs = self.encoder.run_named(
            {
                "pcm": block,
                "dac_attention_mask": _codec_mask(
                    4 * position, 4 * count, 4 * self.chunk_size, self.dac_window, self.dac_width
                ),
                "dac_valid": torch.tensor([4 * position], dtype=torch.int32),
                "dac_current": torch.tensor([4 * count], dtype=torch.int32),
                "attention_mask": _codec_mask(position, count, self.chunk_size, self.window, self.width),
                "valid": torch.tensor([position], dtype=torch.int32),
                "current": torch.tensor([count], dtype=torch.int32),
            },
            outputs=("codes",),
        )
        self.position += count
        self.finished = pcm.numel() < self.chunk_samples
        codes = outputs["codes"][0, :, :count].contiguous()
        if (codes < 0).any() or (codes[0] >= self.semantic_size).any() or (codes[1:] >= self.residual_size).any():
            raise ValueError(f"Invalid audio code at frame block {position}")
        return codes

    def encode(self, pcm: torch.Tensor) -> torch.Tensor:
        """Start a fresh recording and return local integer codes [10, ceil(samples / 2048)]."""
        if pcm.ndim != 1 or not 0 < pcm.numel() <= self.max_positions * self.hop_length:
            raise ValueError("Expected one nonempty mono recording within the codec encoder position limit")
        self.reset()
        return torch.cat([self.step(block) for block in pcm.split(self.chunk_samples)], dim=1)


class CodecDecoder:
    """Decode one stream of local codes, keeping attention and convolution history on the device."""

    def __init__(self, owner: SessionOwner, model_dir: Path, cfg: dict) -> None:
        self.chunk_size = int(cfg["codec_chunk_size"])
        self.window = int(cfg["codec_window"])
        self.max_positions = int(cfg["codec_max_positions"])
        self.num_codebooks = int(cfg["num_codebooks"])
        self.semantic_size = int(cfg["semantic_end_token_id"]) - int(cfg["semantic_start_token_id"]) + 1
        self.residual_size = int(cfg["residual_codebook_size"])
        self.hop_length = int(cfg["hop_length"])
        self.sample_rate = int(cfg["sample_rate"])
        self.decoder = owner.open_session(
            model_dir / cfg["codec_decoder_path"], ports_path=model_dir / cfg["codec_decoder_ports_path"]
        )
        self.decoder.require_inputs(("codes", "attention_mask", "valid", "current"))
        self.decoder.require_outputs(("pcm",))
        if self.decoder.input_shape("codes") != (1, self.num_codebooks, self.chunk_size):
            raise ValueError("Unexpected codec codebook shape")
        if self.decoder.output_shape("pcm") != (1, 1, self.chunk_size * self.hop_length):
            raise ValueError("Unexpected codec waveform length")
        self.width = self.decoder.input_shape("attention_mask")[-1]
        if self.width < self.window - 1 + self.chunk_size or len(self.decoder.cache_names) != 16:
            raise ValueError("Expected eight pairs of sliding KV buffers and a complete causal window")
        self.histories = tuple(
            name for name in self.decoder.logical_input_names if name.startswith(("upsample_cache_", "dac_state_"))
        )
        if len(self.histories) != 20:
            raise ValueError("Expected two ConvNeXt and eighteen DAC histories")
        self.decoder.require_outputs(tuple(f"next_{name}" for name in self.histories))
        self.reset()

    def reset(self) -> None:
        self.decoder.reset_caches()
        # CraftSession rotates the paired device buffers on sync. Zero the currently bound inputs.
        for name in self.histories:
            self.decoder.zero_input(name)
        self.position = 0
        self.finished = False

    @torch.inference_mode()
    def step(self, codes: torch.Tensor) -> torch.Tensor:
        """Consume [10, T] integer indices. Only the last call of a stream may be short."""
        if codes.ndim != 2 or codes.shape[0] != self.num_codebooks or not 1 <= codes.shape[1] <= self.chunk_size:
            raise ValueError("Expected [num_codebooks, 1..chunk_size] codes")
        if codes.dtype not in (torch.int16, torch.int32, torch.int64) or (codes < 0).any():
            raise ValueError("Expected nonnegative integer codec indices")
        count = codes.shape[1]
        # RVQ clamps residuals inside the decoder. Keep the full 4096-way IDs for feedback and history.
        if (codes >= self.semantic_size).any():
            raise ValueError("Code outside the Drama 3 vocabulary")
        block = torch.zeros((1, self.num_codebooks, self.chunk_size), dtype=torch.int32)
        block[0, :, :count] = codes
        if self.finished:
            raise RuntimeError("Reset the codec after a partial final chunk")
        position = self.position
        if position + count > self.max_positions:
            raise ValueError("Codec stream exceeds the rotary table")
        inputs = {
            "codes": block,
            "attention_mask": _codec_mask(position, count, self.chunk_size, self.window, self.width),
            "valid": torch.tensor([position], dtype=torch.int32),
            "current": torch.tensor([count], dtype=torch.int32),
        }
        outputs = self.decoder.run_named(inputs, outputs=("pcm",))
        self.position += count
        self.finished = count < self.chunk_size
        pcm = outputs["pcm"].reshape(-1)[: count * self.hop_length].float()
        if not torch.isfinite(pcm).all():
            raise FloatingPointError("Nonfinite output from the Drama 3 codec")
        return pcm

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode a complete text chunk, including its final short block."""
        if codes.ndim != 2 or not 0 < codes.shape[1] <= self.max_positions:
            raise ValueError("Expected nonempty codes within the codec decoder position limit")
        self.reset()
        return torch.cat([self.step(block) for block in codes.split(self.chunk_size, dim=1)])


logger = logging.getLogger(__name__)


class FishDrama3(SessionOwner):
    """One owner per device stream. Complete a request before starting the next."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        root = Path(model_dir).expanduser().resolve()
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(cfg["context_length"])
        if not 0 < self.context_length <= 10240 or self.context_length % PREFILL:
            raise ValueError("Expected a whole number of Drama 3 prefill blocks up to 10240 rows")
        tables = CodebookEmbedding(
            load_file(root / cfg["embedding_path"])["weight"],
            load_file(root / cfg["codebook_embedding_path"])["weight"],
            semantic_start_token_id=cfg["semantic_start_token_id"],
            semantic_end_token_id=cfg["semantic_end_token_id"],
            eos_token_id=cfg["eos_token_id"],
        )
        self.prompts = PromptBuilder(Tokenizer.from_file(str(root / cfg["tokenizer_path"])), tables)
        self.generation = Drama3Generation(tables, self.run, context_length=self.context_length)
        self.sample_rate = int(cfg["sample_rate"])

        with self.loading_sessions(weight_manager):
            # Install each shared manifest once, including the combined encoder/decoder package.
            install_weight_packages(cfg, root, self.weight_manager)
            self.pairs = {}
            for name in ("llm", *(f"mtp_{j}" for j in range(1, NUM_CODEBOOKS))):
                prefill, decode = load_attention_pair(self, root, cfg["attention_pairs"][name])
                self.pairs[name] = prefill, decode
                for session, length in ((prefill, PREFILL), (decode, 1)):
                    session.require_inputs(("hidden", "position_ids", "valid", "current"))
                    session.require_inputs(("linear_mask",) if name == "llm" else ("semantic", "code_ids"))
                    if name == "mtp_1":
                        session.require_inputs(("unseen",))
                    session.require_outputs(("hidden_states",))
                    shape = (1, length, tables.text.shape[1])
                    if session.input_shape("hidden") != shape or session.output_shape("hidden_states") != shape:
                        raise ValueError(f"Incompatible {name} hidden state for length {length}")
                    if session.input_dtype("hidden") != tables.text.dtype:
                        raise ValueError(f"Unexpected embedding dtype for {name}")
                    if name == "llm" or length == 1:
                        width = len(tables.text) if name == "llm" else tables.size
                        if session.output_shape("logits") != (1, 1, width):
                            raise ValueError(f"Unexpected {name} vocabulary")
            self.encoder = CodecEncoder(self, root, cfg)
            self.decoder = CodecDecoder(self, root, cfg)

    def run(self, component: str, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        prefill, decode = self.pairs[component]
        length = inputs["hidden"].shape[1]
        if length not in (PREFILL, 1):
            raise ValueError(f"Unexpected {component} sequence length {length}")
        session = decode if length == 1 else prefill
        outputs = ("hidden_states", "logits") if length == 1 or component == "llm" else ("hidden_states",)
        return session.run_named(inputs, outputs=outputs)

    def prepare(self, text: str, references: Sequence[Turn] = (), *, single_chunk: bool = False) -> PromptSequence:
        return self.prompts.prepare(text, references, single_chunk=single_chunk, capacity=self.context_length)

    def generate(
        self,
        prompts: PromptSequence,
        *,
        max_new_tokens: int = 1024,
        sampling: Sampling = Sampling(),
        generator: torch.Generator | None = None,
    ) -> Iterator[Tensor]:
        """Yield local [10, T] codes for each nonempty text chunk."""
        if max_new_tokens <= 0:
            max_new_tokens = 2048 if prompts.single_chunk else 600
        generated = False
        for user in prompts.turns:
            prompt = prompts.prompt(user)
            # A chunk is a new conversation. Its only history is in the rebuilt prompt.
            for prefill, decode in self.pairs.values():
                prefill.reset_caches()
                prefill.bind_shared_caches(decode)
            frames, reason = self.generation.generate(
                prompt,
                max_new_tokens=min(max_new_tokens, self.context_length - len(prompt)),
                sampling=sampling,
                generator=generator,
            )
            if reason == "length":
                logger.warning("Reached the frame budget before EOS, audio may be truncated")
            if len(frames):
                generated = True
                prompts.push(user, frames)
                yield frames[:, 1:].T.contiguous()
        if not generated:
            raise RuntimeError("Drama 3 emitted EOS before generating any audio")

    def stream(
        self,
        text: str,
        references: Sequence[Turn] = (),
        *,
        single_chunk: bool = False,
        max_new_tokens: int = 1024,
        sampling: Sampling = Sampling(),
        seed: int | None = None,
    ) -> Iterator[Tensor]:
        """Decode each completed text chunk independently."""
        prompts = self.prepare(text, references, single_chunk=single_chunk)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        chunks = self.generate(prompts, max_new_tokens=max_new_tokens, sampling=sampling, generator=generator)
        return (self.decoder.decode(codes) for codes in chunks)
