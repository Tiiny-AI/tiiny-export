import hashlib
import json
import os
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F


PROFILES = ("reference", "host", "logits", "decisions")


def select_profile(requested, cfg, budget):
    if requested not in PROFILES:
        raise ValueError(f"Unknown Qwen4 decode profile {requested!r}")
    if requested == "decisions" and (
        cfg.temperature != 0
        or cfg.repetition_penalty != 1
        or cfg.presence_penalty != 0
        or cfg.frequency_penalty != 0
        or budget
    ):
        return "logits"
    return requested


def load_candidates(model, directory):
    config = json.loads((directory / "config.json").read_text())
    index = model.model_dir / model.config["weight_manifests"]["llm"]
    if hashlib.sha256(index.read_bytes()).hexdigest() != config["base_index_sha256"]:
        raise ValueError("Incompatible Fable5 weights")
    for key in ("decode_path", "prefill_path"):
        if model.config[key] != config[key]:
            raise ValueError(f"Incompatible Fable5 {key}")
    if model.context_length != 262144 or model.ple is None or model.config.get("dflash2"):
        raise ValueError("Expected ordinary Fable5 256K with PLE")
    if config.get("weight_manifests"):
        from tiiny_example.common.runtime.weights import install_weight_packages

        install_weight_packages(config, directory, model.weight_manager)
    model.decode_profiles = {"reference": model.decode, "host": model.decode}
    for role, path in config["alternatives"].items():
        session = model.open_session(directory / path, dummy_all_caches=True)
        if session.input_shape("hidden") != (1, 1, 2048) or session.logical_output_names[0] != role:
            raise ValueError(f"Invalid decoder contract for {role}")
        model.prefill.port_map.cache_bindings(session.port_map)
        model.decode_profiles[role] = session
    model.profile = os.environ.get("QWEN4_DECODE", "logits")


def lookup_token(ple, token):
    if ple.ngram_size != 3:
        return ple.lookup(np.array([token], dtype=np.int64))
    older, recent = ple.prev_tokens
    ple.prev_tokens[:] = recent, token
    if recent == ple.eos_token_id:
        older = ple.eos_token_id
    mixed = np.multiply(ple.layer_multipliers, (token, recent, older), dtype=np.int64)
    mixed[1] ^= mixed[0]
    mixed[2] ^= mixed[1]
    rows = np.remainder(mixed[1:, None], ple.head_vocab_sizes.reshape(2, -1)).reshape(-1)
    rows += ple.head_offsets
    fd = getattr(ple, "row_file", None)
    if fd is not None:
        for row in rows.tolist():
            os.posix_fadvise(fd, row * ple.row_bytes, ple.row_bytes, os.POSIX_FADV_WILLNEED)
    return torch.from_numpy(ple.dequantize_rows(rows).reshape(1, 1, ple.ple_embed_dim))


def compatible_state(session):
    ports = session.port_map
    src, dst = ports.resolve_input("ple_conv_in"), ports.resolve_output("ple_conv_out")
    device = session.model
    a, b = device.get_input_info(src), device.get_output_info(dst)
    if (tuple(a.shape), a.dtype, a.mem_size, a.format) != (tuple(b.shape), b.dtype, b.mem_size, b.format):
        return None
    return src, dst


class Decode:
    def __init__(self, model, config, budget):
        self.model = model
        self.profile = select_profile(model.profile, config, budget)
        self.session = model.decode_profiles[self.profile]
        self.optimized = self.profile != "reference"
        self.output = "decisions" if self.profile == "decisions" else "logits"
        self.state_ports = compatible_state(self.session) if self.optimized else None
        self.position = torch.empty(1, dtype=torch.int32)
        self.valid = torch.empty(1, dtype=torch.int32)
        self.current = torch.ones(1, dtype=torch.int32)
        self.mask = torch.ones(1, 1, dtype=torch.float16)
        self.steps = self.read_bytes = self.write_bytes = 0
        self.inputs_s = self.upload_s = self.run_s = self.download_s = self.rotate_s = 0.0
        self.start = perf_counter()
        model.decode = self.session

    def prefill(self, inputs, last):
        outputs = ("logits", "ple_conv_out") if last or not self.optimized else ("ple_conv_out",)
        return self.model.prefill.run_named(inputs, outputs=outputs)

    def begin(self):
        self.decode_start = perf_counter()

    def _inputs(self, token, past, position):
        m = self.model
        if self.optimized:
            ids = self.position.fill_(position)
            hidden = m.embedding_weight[token].view(1, 1, -1)
            embedding = lookup_token(m.ple, token)
            valid = self.valid.fill_(past)
            current, mask = self.current, self.mask
        else:
            ids = torch.full((1,), position, dtype=torch.int32)
            hidden = F.embedding(torch.tensor([[token]]), m.embedding_weight)
            embedding = m.ple.lookup(torch.tensor([[token]], dtype=torch.long))
            valid = torch.tensor([past], dtype=torch.int32)
            current, mask = torch.tensor([1], dtype=torch.int32), torch.ones((1, 1), dtype=torch.float16)
        inputs = {
            "hidden": hidden,
            "time_position_ids": ids,
            "height_position_ids": ids,
            "width_position_ids": ids,
            "valid": valid,
            "current": current,
            "linear_mask": mask,
            "ple_embedding": embedding,
        }
        if not self.steps or not self.state_ports:
            inputs["ple_conv_in"] = m.ple_conv_state
        return inputs

    def step(self, token, past, position):
        start = perf_counter()
        inputs = self._inputs(token, past, position)
        ready = perf_counter()
        session = self.session
        session.run_named(inputs, outputs=())
        ran = perf_counter()
        result = session.output(self.output)
        if not self.state_ports:
            self.model.ple_conv_state = session.output("ple_conv_out").to(torch.float16).contiguous()
        downloaded = perf_counter()
        if self.state_ports:
            src, dst = self.state_ports
            device = session.model
            previous = device.get_dev_input(src)
            session.set_runtime_input("ple_conv_in", device.get_dev_output(dst))
            device.set_dev_output(dst, previous)
        self.rotate_s += perf_counter() - downloaded
        self.steps += 1
        self.inputs_s += ready - start
        self.upload_s += ran - ready - session.kernel_seconds
        self.run_s += session.kernel_seconds
        self.download_s += downloaded - ran
        self.write_bytes += sum(t.numel() * t.element_size() for t in inputs.values())
        self.read_bytes += result.numel() * result.element_size()
        if not self.state_ports:
            state = self.model.ple_conv_state
            self.read_bytes += state.numel() * state.element_size()
        if self.output == "decisions":
            choice = int(result.item())
            if not 0 <= choice < self.model.embedding_weight.shape[0]:
                raise ValueError("Invalid greedy token")
            return choice
        return result

    def finish(self, tokens):
        elapsed = perf_counter() - self.decode_start
        other = elapsed - self.inputs_s - self.upload_s - self.run_s - self.download_s - self.rotate_s
        return {
            "profile": self.profile,
            "device_ple": bool(self.state_ports),
            "steps": self.steps,
            "prefill_s": self.decode_start - self.start,
            "decode_s": elapsed,
            "inputs_s": self.inputs_s,
            "upload_and_setup_s": self.upload_s,
            "run_sync_and_state_s": self.run_s,
            "download_s": self.download_s,
            "ple_swap_s": self.rotate_s,
            "other_s": other,
            "upload_bytes": self.write_bytes,
            "download_bytes": self.read_bytes,
            "token_digest": hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
            "tokens_per_second": max(len(tokens) - 1, 0) / max(elapsed, 1e-9),
        }
