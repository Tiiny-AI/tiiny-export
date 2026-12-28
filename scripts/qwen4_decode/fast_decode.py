import json
import mmap
import os
import weakref
from time import perf_counter

import numpy as np
import torch


if __package__:
    from .decode import Decode, compatible_state, load_candidates
else:
    from decode import Decode, compatible_state, load_candidates


def load_fast(model, directory):
    config = json.loads((directory / "config.json").read_text())
    if not config.get("shortlist") or set(config["alternatives"]) != {"logits"}:
        raise ValueError("Expected a Fable5 shortlist overlay")
    load_candidates(model, directory)
    primary = model.decode_profiles["logits"]
    if not {"short_scores", "short_ids"}.issubset(primary.logical_output_names):
        raise ValueError("Missing shortlist outputs")
    if model.profile not in model.decode_profiles:
        raise ValueError(f"Unknown shortlist profile {model.profile!r}")
    model.twins = {}
    if compatible_state(primary):
        path = directory / config["alternatives"]["logits"]
        twin = model.open_session(path, dummy_all_caches=True)
        if primary._state_pairs != twin._state_pairs or compatible_state(primary) != compatible_state(twin):
            raise ValueError("Recurrent buffers do not match")
        model.twins[primary] = twin

    table = model.ple.table
    if hasattr(table, "_mmap") and hasattr(mmap, "MADV_RANDOM"):
        table._mmap.madvise(mmap.MADV_RANDOM)
        if hasattr(os, "posix_fadvise"):
            fd = os.open(table.filename, os.O_RDONLY)
            weakref.finalize(model.ple, os.close, fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            model.ple.row_file = fd


def connect(dst, name, src, output):
    a = dst.get_input_info(name)
    b = src.get_output_info(output)
    if (tuple(a.shape), a.dtype, a.mem_size, a.format) != (tuple(b.shape), b.dtype, b.mem_size, b.format):
        raise ValueError(f"Incompatible recurrent ports {name}, {output}")
    dst.set_dev_input(name, src.get_dev_output(output))


def eligible(config):
    return (
        0 < config.top_k <= 20
        and 0 < config.top_p < 1
        and 0.01 <= config.temperature <= 5.0
        and config.repetition_penalty == 1
        and config.presence_penalty == 0
        and config.frequency_penalty == 0
        and config.min_p == 0
    )


def usable(scores, ids, config, vocab_size):
    k = config.top_k
    if (
        len(ids) != 32
        or len(scores) != 32
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 0)
        or np.any(ids >= vocab_size)
        or not np.isfinite(scores).all()
        or not np.all(scores[1:] <= scores[:-1])
        or scores[k - 1] <= scores[-1]
        or len(np.unique(ids)) != 32
    ):
        return False
    ties = np.flatnonzero(scores[:k] == scores[1 : k + 1])
    if not len(ties):
        return True
    logits = scores[:k].astype(np.float64)
    weights = np.exp((logits - logits[0]) / config.temperature)
    return weights[: ties[0]].sum() > (config.top_p + 1e-4) * weights.sum()


class FastDecode(Decode):
    def __init__(self, model, config, budget):
        super().__init__(model, config, budget)
        self.second = model.twins.get(self.session)
        self.config = config
        self.short = not budget and self.second is not None and eligible(config)
        self.trial_sampler = None
        self.nshort = self.fallbacks = 0
        if self.second is not None:
            self.ports = list(self.session._state_pairs.items()) + [self.state_ports]

    def scores(self, session):
        if self.short and self.trial_sampler is not None:
            ids = session.output("short_ids").numpy().reshape(-1)
            scores = session.output("short_scores").numpy().reshape(-1)
            self.read_bytes += ids.nbytes + scores.nbytes
            if usable(scores, ids, self.config, self.model.embedding_weight.shape[0]):
                draw = int(self.trial_sampler(torch.from_numpy(scores), None).item())
                token = int(ids[draw])
                self.trial_sampler.generated_ids[-1] = token
                self.nshort += 1
                return token
            self.fallbacks += 1
        logits = session.output("logits")
        self.read_bytes += logits.numel() * logits.element_size()
        return logits

    def step(self, token, past, position):
        if self.second is None:
            return super().step(token, past, position)
        start = perf_counter()
        first, second = self.session, self.second
        inputs = self._inputs(token, past, position)
        ready = perf_counter()
        session = second if self.steps % 2 else first
        device = session.model
        if self.steps == 0:
            for name in first.cache_names:
                if name not in first._state_pairs:
                    second.model.set_dev_input(name, first.model.get_dev_input(name))
            for name, out in self.ports:
                connect(second.model, name, first.model, out)
        if self.steps == 1:
            for name, out in self.ports:
                connect(first.model, name, second.model, out)
        for name, tensor in inputs.items():
            if self.steps > 1 and name in ("linear_mask", "current"):
                continue
            if name in ("height_position_ids", "width_position_ids"):
                if self.steps < 2:
                    source = session.port_map.resolve_input("time_position_ids")
                    device.set_dev_input(session.port_map.resolve_input(name), device.get_dev_input(source))
                continue
            session.set_input(name, tensor)
            self.write_bytes += tensor.numel() * tensor.element_size()
        begin = perf_counter()
        device.run()
        device.sync()
        ran = perf_counter()
        result = self.scores(session)
        end = perf_counter()
        self.steps += 1
        self.inputs_s += ready - start
        self.upload_s += begin - ready
        self.run_s += ran - begin
        self.download_s += end - ran
        return result

    def finish(self, tokens):
        return dict(
            super().finish(tokens),
            compact_steps=self.nshort,
            dense_fallbacks=self.fallbacks,
            alternate=bool(self.second),
        )
