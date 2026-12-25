"""Glimmer DFlash-2 chat decoding using the 176-position, 49,152-token draft policy."""

import numpy as np
import torch
from safetensors.torch import load_file

from .dflash_cache import TAPS, WIDTHS, CacheBindings, i32, require


def width_for(confidence, allowed):
    reach = np.cumprod(confidence)
    # Cost of widening the verifier, tuned on XH2. The target still chooses every token.
    values = [(1 + sum(reach[: w - 1])) / (1 + 0.07 * (w - 2)) for w in allowed]
    return allowed[int(np.argmax(values))]


class Assistant:
    def __init__(self, model, session):
        cfg = model.config["dflash2"]
        self.model = model
        self.s = session("assistant", 16)
        self.s.set_runtime_input("taps", self.s.model.get_dev_input(self.s.port_map.resolve_input("taps")))
        self.context = self.s.input_shape("taps")[1]
        self.block = self.s.input_shape("hidden")[1]
        if (self.block, self.context) != (16, 176):
            raise ValueError("Expected the 176-position DFlash-2 graph")
        n = self.context + self.block
        phase = torch.outer(
            torch.arange(n, dtype=torch.float32),
            500000.0 ** (-torch.arange(0, 128, 2) / 128),
        ).repeat(1, 2)[None, None]
        self.cos = phase.cos().half()
        self.sin = phase.sin().half()
        self.mask = torch.zeros(tuple(self.s.input_shape("mask")), dtype=torch.float16)
        self.hidden = model.embedding_weight[[201818] * self.block].unsqueeze(0).contiguous()
        codes = load_file(model.model_dir / cfg["codebooks"])
        self.prev = codes["predecessor_codebook"]
        self.next = codes["successor_codebook"]
        self.head = session("shortlist", 7)
        self.vocab = load_file(model.model_dir / cfg["tokens"])["tokens"]
        if len(self.vocab) != 49152 or int(self.vocab.max()) >= 202048 or int(self.vocab.min()) < 0:
            raise ValueError("Invalid DFlash-2 vocabulary")

    def reset(self):
        self.filled = 0
        self.pointer = 0
        self.s.zero_input("taps")

    def append(self, states, count):
        if not 0 < count <= self.context:
            raise ValueError("Invalid feature count")
        new = torch.cat([states[t][:, :count] for t in TAPS], dim=2)
        left = min(self.context - self.pointer, count)
        self.s.set_input_slice("taps", 1, self.pointer, new[:, :left])
        if left < count:
            self.s.set_input_slice("taps", 1, 0, new[:, left:])
        self.pointer = (self.pointer + count) % self.context
        self.filled = min(self.context, self.filled + count)

    def propose(self, anchor):
        self.hidden[0, 0].copy_(self.model.embedding_weight[anchor])
        self.mask.zero_()
        self.mask[..., self.filled : self.context] = -1e4

        def rotate(x):
            offset = self.context - self.pointer
            return torch.cat(
                (
                    x[:, :, offset : self.context],
                    x[:, :, :offset],
                    x[:, :, self.context :],
                ),
                dim=2,
            )

        inputs = {
            "hidden": self.hidden,
            "cos": rotate(self.cos),
            "sin": rotate(self.sin),
            "mask": self.mask,
        }
        outputs = self.s.run_named(inputs, outputs=("proposal", "gate"))
        x = outputs["proposal"]
        v = self.head.run_named({"hidden": x}, outputs=("scores", "candidates"))
        scores = v["scores"].reshape(7, 16).float()
        ids = v["candidates"].reshape(7, 16).long()
        if not bool(torch.isfinite(scores).all()) or int(ids.min()) < 0 or int(ids.max()) >= 49152:
            raise ValueError("Invalid draft candidates")
        ids = self.vocab[ids]
        gate = outputs["gate"].reshape(7, 256).float()
        succ = self.next[ids].float()
        token = anchor
        guesses = []
        confidence = []
        for j in range(7):
            correction = succ[j] @ (self.prev[token].float() * gate[j])
            row = scores[j] * 1.6 + correction
            best = int(row.argmax())
            token = int(ids[j, best])
            guesses.append(token)
            confidence.append(float((row / 1.6).softmax(-1)[best]))
        return guesses, confidence


class DFlash(CacheBindings):
    def __init__(self, model):
        self.model = model
        self.regular = model.prefill
        self.graphs = model.config["dflash2"]["graphs"]
        self.widths = {name: sorted(map(int, self.graphs.get(name, ()))) for name in WIDTHS}
        require(self.widths == WIDTHS and set(self.graphs) == set(WIDTHS), "Incomplete Muse DFlash-2 package")
        self.cache = {}
        self.init_cache()
        self.short_masks = torch.zeros(4096, dtype=torch.float16)
        self.short_masks[2048:] = torch.finfo(torch.float16).min
        self.short_valid = (self.short_masks == 0).half()
        self.ints = [i32(i) for i in range(2049)]
        self.assistant = Assistant(model, self.session)

    def integer(self, i):
        return self.ints[i]

    def session(self, name, width):
        if (name, width) in self.cache:
            return self.cache[name, width]
        spec = self.graphs[name][str(width)]
        path = self.model.model_dir / spec["path"]
        ports = self.model.model_dir / spec["ports"]
        shared = name in ("verify", "rolling", "draft_prefill", "repair")
        kwargs = {"dummy_all_caches": shared}
        if name == "repair" and self.private is None:
            from tiiny_example.common.runtime.ports import PortMap

            # Allocate only scratch K. Every V input is bound to the main model.
            values = [key for _, key, _ in PortMap.from_file(ports).cache_ports[1::2]]
            kwargs = {"dummy_inputs": values}
        session = self.model.open_session(path, ports_path=ports, **kwargs)
        if name in ("verify", "rolling"):
            self.split_bind(session)
        elif name == "repair":
            self.replay_bind(session)
        elif name == "draft_prefill":
            self.regular.bind_shared_caches(session)
        self.cache[name, width] = session
        return session

    def prefill(self, ids):
        self.regular.reset_caches()
        self.assistant.reset()
        length = ids.shape[1]
        if length > 256:
            # Standard prefill for long prompts. Seed history after the first block.
            from .smoke import prefill_prompt

            return prefill_prompt(self.model, None, ids, None, -1)[0]
        width = next(w for w in self.widths["draft_prefill"] if w >= length)
        session = self.session("draft_prefill", width)
        hidden = torch.nn.functional.pad(self.model.embedding_weight[ids], (0, 0, 0, width - length))
        inputs = {
            "hidden": hidden,
            "past": i32(0),
            "current": i32(length),
            "mask": self.model._attention_mask(width, 0),
        }
        logits = session.run_named(inputs, outputs=("logits",))["logits"]
        count = min(length, self.assistant.context)
        try:
            states = {k: session.get_output_slice(k, 1, length - count, count) for k in TAPS}
        except (ValueError, RuntimeError, AttributeError):
            states = {k: session.output(k)[:, length - count : length] for k in TAPS}
        self.assistant.append(states, count)
        return logits

    def step(self, token, past):
        inputs = {
            "hidden": self.model.embedding_weight[token].view(1, 1, -1),
            "mask": self.model._attention_mask(1, past),
            "past": i32(past),
            "current": i32(1),
        }
        return self.model.decode.run_named(inputs, outputs=("logits",))["logits"]

    def tokens(self, ids, logits, limit, sampler=None):
        """Yield only target choices. Call prefill on a fresh cache before each request."""

        def choose(row):
            scores = row.reshape(-1)
            return int(scores.argmax() if sampler is None else sampler(scores, ids))

        past = ids.shape[1]
        require(0 < limit <= self.model.context_length - past, "Invalid decode limit")
        anchor = choose(logits)
        if anchor in self.model.eos_ids:
            return
        yield anchor
        left = limit - 1
        scratch_used = False
        while left:
            name = "rolling" if past >= 2047 else "verify"
            end = self.scratch if name == "rolling" else 2048
            allowed = [w for w in self.widths[name] if past + w <= end]
            if not allowed:
                if scratch_used:
                    self.clear_tail()
                    scratch_used = False
                anchor = choose(self.step(anchor, past))
                past += 1
                if anchor in self.model.eos_ids:
                    return
                yield anchor
                left -= 1
                continue

            guesses, confidence = self.assistant.propose(anchor)
            width = width_for(confidence, allowed) if self.assistant.filled else min(allowed)
            parent = self.session(name, width)
            self.save_tail(past, width)
            scratch_used = True
            states = self.eval_block(parent, [anchor, *guesses[: width - 1]], past, sampler is None)
            for row in range(width):
                anchor = states["winners"][row] if sampler is None else choose(states["logits"][0, row])
                if anchor in self.model.eos_ids:
                    return
                yield anchor
                left -= 1
                if not left:
                    return
                if row + 1 == width or guesses[row] != anchor:
                    break
            # The replacement token is the next anchor. Replaying it here would
            # consume it twice. Only inputs through the first mismatch commit.
            count = row + 1
            self.rollback(parent, past, width, count)
            past += count
            self.assistant.append(states, count)
