"""Share XH2 caches with the block verifier and repair rejected global-V packs."""

import numpy as np
import torch


TAPS = tuple(f"tap_{i}" for i in (1, 13, 25, 37, 49))
G = tuple(range(3, 52, 4))
VS = tuple(f"v_{i}" for i in G)
WIDTHS = {
    "verify": [2, 3, 4, 6, 8],
    "rolling": [2, 4, 8],
    "draft_prefill": [128, 192, 256],
    "repair": [2, 3, 4, 6, 8],
    "rank": [2, 3, 4, 6, 8],
    "shortlist": [7],
    "assistant": [16],
}


def i32(n):
    return torch.tensor([n], dtype=torch.int32)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_storage(a, b):
    return (tuple(a.shape), a.dtype, a.mem_size, a.format) == (tuple(b.shape), b.dtype, b.mem_size, b.format)


def bind_checked(src, dst, route):
    pairs = []
    for i, (role, target, spec) in enumerate(dst.port_map.cache_ports):
        index = route(i)
        if index is None:
            continue
        source_role, key, ref = src.port_map.cache_ports[index]
        require(
            role == source_role
            and spec == ref
            and src.port_map.cache_layouts.get(key) == dst.port_map.cache_layouts.get(target)
            and same_storage(src.model.get_input_info(key), dst.model.get_input_info(target)),
            f"Incompatible cache ports {key} and {target}",
        )
        pairs.append((key, target))
    src.share_inputs(dst, pairs)


class CacheBindings:
    def init_cache(self):
        # Three aligned packs at the end of the real cache serve as a zero
        # page and a two-pack backup. Ordinary decode can still use them.
        self.scratch = self.model.context_length - 192
        require(self.scratch >= 2048 and self.scratch % 64 == 0, "Invalid draft cache capacity")
        self.private = None
        ports = self.regular.port_map.cache_ports
        require(
            len(ports) == 104 and all(meta["shape"][2] == self.model.context_length for _, _, meta in ports),
            "Incompatible target KV cache",
        )
        self.global_v = [ports[2 * i + 1][1] for i in G]
        for k in self.global_v:
            spec = self.regular.port_map.cache_layouts[k]
            require(spec["pack_axis"] == 2 and spec["strides"][-2:] == [128, 1], "Unexpected packed V layout")
        self.replay_zeros = {
            "q": torch.zeros((1, 32, 1, 128), dtype=torch.float16),
            "k": torch.zeros((1, 2, 1, 128), dtype=torch.float16),
        }

    def split_bind(self, s):
        w = s.input_shape("hidden")[1]
        mixed = "valid" in s.port_map.logical_inputs
        route = [2 * j + k for j in range(52) for r in range(w if j in G or not mixed else 1) for k in (0, 1)]
        require(len(s.port_map.cache_ports) == len(route), "Invalid verifier ports")
        bind_checked(self.regular, s, route.__getitem__)

    def replay_bind(self, s):
        require(len(s.port_map.cache_ports) == 26, "Invalid repair ports")
        # All widths use the same scratch keys. Never let repair overwrite
        # the real K cache. V is restored and then replayed in target order.
        if self.private is None:
            for _, name, _ in s.port_map.cache_ports[::2]:
                s.model.zero_input(name)
            self.private = s
        else:
            bind_checked(self.private, s, lambda i: i if i % 2 == 0 else None)
        bind_checked(self.regular, s, lambda i: 2 * G[i // 2] + 1 if i % 2 else None)

    def rank_rows(self, s, key, num):
        pick = self.session("rank", num)
        if getattr(pick, "logit_binding", None) != (s, key):
            physical = s.port_map.resolve_output(key)
            src = s.model.get_output_info(physical)
            dst = pick.model.get_input_info(pick.port_map.resolve_input("logits"))
            require(same_storage(src, dst), "Incompatible rank input")
            pick.set_runtime_input("logits", s.model.get_dev_output(physical))
            pick.logit_binding = (s, key)
        top = pick.run_named({}, outputs=("scores", "candidates"))
        scores = top["scores"].reshape(num, 4).numpy()
        ids = top["candidates"].reshape(num, 4).numpy()
        require(np.all(np.isfinite(scores)) and np.min(ids) >= 0 and np.max(ids) < 202048, "Invalid ranking")
        # A tie needs the ordinary sampler's exact tie ordering.
        result = []
        for r in range(num):
            i = scores[r].argmax()
            result.append(int(ids[r, i]) if np.count_nonzero(scores[r] == scores[r, i]) == 1 else None)
        return result

    def eval_block(self, s, block, past, rank):
        w = len(block)
        args = {"hidden": self.model.embedding_weight[block][None]}
        if "valid" in s.port_map.logical_inputs:
            require(past + w <= 2048, "Block crosses sliding attention window")
            args["current"] = self.integer(1)
            for j in range(w):
                args[f"past{j}"] = self.integer(past + j)
            # The first query sees past+1 keys. The next query sees one more.
            start = 2047 - past
            mask = self.short_masks[start - w + 1 : start + 2048].unfold(0, 2048, 1).flip(0).contiguous()
            valid = self.short_valid[start - w + 1 : start + 2048].unfold(0, 2048, 1).flip(0).contiguous()
            args.update(
                length=self.integer(w),
                valid=valid.view(1, w, 2048, 1),
                mask=mask.view(1, 1, w, 2048),
            )
        elif "past0" in s.port_map.logical_inputs:
            require(2047 <= past and past + w <= self.scratch, "Invalid rolling positions")
            args["current"] = i32(1)
            for j in range(w):
                args[f"past{j}"] = i32(past + j)
                args[f"mask{j}"] = self.model._attention_mask(1, past + j)
        else:
            raise ValueError("Unexpected verifier ports")
        if not rank:
            # Sampling consumes full target scores only up to the first rejection.
            return s.run_named(args, outputs=TAPS + ("logits",))
        states = s.run_named(args, outputs=TAPS)
        winners = self.rank_rows(s, "logits", w)
        if None in winners:
            full = s.output("logits").reshape(w, 202048)
            winners = [int(full[j].argmax()) if token is None else token for j, token in enumerate(winners)]
        states["winners"] = winners
        return states

    def save_tail(self, past, w, back=False):
        # Two aligned 64-token packs cover every tested write, even across a boundary.
        # A zero page precedes the scratch pages. Clear both before returning them to decode.
        require(0 <= past and past + w <= self.scratch and 1 <= w <= 8, "Invalid speculative cache span")
        start = (past // 64) * 64
        size = 64 if past + w <= start + 64 else 128
        src, dst = (self.scratch + 64, start) if back else (start, self.scratch + 64)
        for name in self.global_v:
            self.regular.copy_input_slice(name, 2, src, dst, size)

    def clear_tail(self):
        for name in self.global_v:
            for pos in (self.scratch + 64, self.scratch + 128):
                self.regular.copy_input_slice(name, 2, self.scratch, pos, 64)

    def bind_repair(self, s, w):
        replay = self.session("repair", w)
        if getattr(replay, "source_session", None) is not s:
            for k in VS:
                require(
                    tuple(s.output_shape(k)) == tuple(replay.input_shape(k)) == (1, w, 256)
                    and s.output_dtype(k) == replay.input_dtype(k) == torch.float16,
                    "Invalid repair row format",
                )
                physical = s.port_map.resolve_output(k)
                src = s.model.get_output_info(physical)
                dst = replay.model.get_input_info(replay.port_map.resolve_input(k))
                require(same_storage(src, dst), "Incompatible repair buffers")
                replay.set_runtime_input(k, s.model.get_dev_output(physical))
            replay.source_session = s
        return replay

    def rollback(self, parent, past, w, count):
        if not 1 <= count <= w:
            raise ValueError("Invalid verifier commit length")
        if w == count:
            return
        self.save_tail(past, w, True)
        replay = self.bind_repair(parent, w)
        for j in range(count):
            args = dict(self.replay_zeros, past=i32(past + j), current=i32(1), idx=i32(j))
            replay.run_named(args, outputs=())
