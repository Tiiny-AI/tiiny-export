import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from tiiny_ir.xh2.deploy import export as sdk


def bindings(index):
    result = {}
    for graph in index["graphs"]:
        for b in graph["parameter_bindings"]:
            tid = b["transform_id"]
            value = int(b["weight_hash"], 16)
            if tid and result.setdefault(tid, value) != value:
                raise ValueError("Ambiguous source weight")
    return result


def requirements(graph):
    groups = defaultdict(list)
    seen = set()
    for r in graph.weight_requirements:
        if r.transform_id and r.transform_id not in seen:
            seen.add(r.transform_id)
            if len(r.sources) != 1:
                raise ValueError("Expected one source per transform")
            groups[r.sources[0].checkpoint_key].append(r)
    return groups


def classes(serial, pair, known):
    def signature(reqs):
        return tuple((r.program_id, r.byte_size, str(r.physical_layout)) for r in reqs)

    groups = defaultdict(list)
    for key, reqs in pair.items():
        if any(r.transform_id not in known for r in reqs):
            if key in (
                "model.hc.two",
                "model.gdn.minus_one",
                "model.gdn.chunk_scale",
                "model.ple.inv_sqrt_d",
                "model.rotary.mask_w",
                "model.rotary.mask_h",
                "model.rotary.mask_t",
            ):
                continue
            if not key.endswith(
                (
                    "linear_attn.dt_bias",
                    "linear_attn.A_log",
                    "linear_attn.out_proj.mantissa",
                    "linear_attn.out_proj.scale",
                    "input_mix_weight_down.mantissa",
                    "input_mix_weight_down.scale",
                )
            ):
                raise ValueError(f"Unexpected projection {key}")
            groups[signature(serial[key]), signature(reqs)].append(key)
    return list(groups.values())


def samples(graph, grouped, keys, seed, work):
    rng = np.random.default_rng(seed)
    data = {}
    for key in keys:
        spec = grouped[key][0].sources[0]
        if spec.dtype == "int8":
            value = rng.integers(-7, 8, spec.shape, dtype=np.int8)
        else:
            value = np.exp2(rng.uniform(-13, 1, spec.shape)).astype(spec.dtype)
        if spec.shape == (32,):
            value = rng.choice(np.arange(1, 11000), size=32, replace=False).astype(np.uint16).view(np.float16)
        data[key] = value

    class Capture(sdk._Writer):
        def __init__(self):
            super().__init__(None)
            self.buf = {}

        def store(self, data, req, **kwargs):
            if req.transform_id:
                self.buf[req.transform_id] = data if isinstance(data, (bytes, memoryview)) else b"".join(data)
            return 0

    writer = Capture()
    writer.converted = {r.transform_id: 0 for k, rs in grouped.items() if k not in keys for r in rs}
    checkpoint = sdk._Checkpoint(data.__getitem__, [graph], work)
    sdk._export_graph(graph, checkpoint, writer, work, work)
    return {k: b"".join(writer.buf[r.transform_id] for r in grouped[k]) for k in keys}


def permutation(a, b):
    if len(a) == 64 and len(b) == 128:
        src = np.frombuffer(a, dtype="V2")
        dst = np.frombuffer(b, dtype="V2")
        lookup = {x.tobytes(): i for i, x in enumerate(src)}
        if len(lookup) != len(src):
            raise ValueError("Duplicate probe entry")
        order = np.array([lookup.get(x.tobytes(), -1) for x in dst])
        if not set(range(len(src))).issubset(order):
            raise ValueError("Missing lane")
        return 2, order
    if len(a) != len(b):
        raise ValueError(f"Size changed from {len(a)} to {len(b)}")
    if a == b:
        return len(a), np.array([0])
    for width in (1024, 512, 256, 128, 64, 32, 16, 8):
        if len(a) % width:
            continue
        x = np.frombuffer(a, dtype=f"V{width}")
        y = np.frombuffer(b, dtype=f"V{width}")
        ia, ib = x.argsort(), y.argsort()
        if np.array_equal(x[ia], y[ib]) and len(np.unique(x)) == len(x):
            order = np.empty_like(ia)
            order[ib] = ia
            return width, order
    raise ValueError("No unique, lossless tile permutation")


def reorder(data, layout):
    width, order = layout
    if len(data) != width * (max(order) + 1):
        raise ValueError("Incomplete projection")
    if min(order) < 0:
        data += bytes(width)
    return np.frombuffer(data, dtype=f"V{width}")[order].tobytes()


def plan(g1, g2, known):
    serial, pair = map(requirements, (g1, g2))
    groups = classes(serial, pair, known)
    keys = [g[0] for g in groups]
    mappings = {}
    print("Layouts", [(g[0], len(g)) for g in groups], flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "ports").mkdir()
        for seed in (143, 79, 923):
            aa = samples(g1, serial, keys, seed, work)
            bb = samples(g2, pair, keys, seed, work)
            for key in keys:
                if key not in mappings:
                    print(key, len(aa[key]), len(bb[key]), flush=True)
                    mappings[key] = permutation(aa[key], bb[key])
                if reorder(aa[key], mappings[key]) != bb[key]:
                    raise ValueError(f"Cannot verify {key}")
            print("Matched seed", seed, flush=True)
    return [(serial[key], pair[key], mappings[group[0]]) for group in groups for key in group]


def link_variants(g1, g2, graphs, index, read, output, resolver):
    known = bindings(index)
    layouts = plan(g1, g2, known)
    sizes = {int(entry["hash"], 16): entry["size"] for entry in index["weights"]}
    output.mkdir(parents=True)
    (output / "ports").mkdir()
    with tempfile.TemporaryDirectory(dir=output) as tmp, (output / "weights.bin").open("xb") as stream:
        work = Path(tmp)
        (work / "ports").mkdir()
        writer = sdk._Writer(stream)
        writer.converted.update(known)
        for src, dst, layout in layouts:
            chunks = []
            for r in src:
                digest = known[r.transform_id]
                chunk = read(digest)
                if len(chunk) != r.byte_size or int.from_bytes(hashlib.sha256(chunk).digest()[:8], "little") != digest:
                    raise ValueError("Corrupt Fable5 input")
                chunks.append(chunk)
            piece = reorder(b"".join(chunks), layout)
            pos = 0
            for req in dst:
                end = pos + req.byte_size
                key = writer.store(piece[pos:end], req)
                if req.transform_id in known and known[req.transform_id] != key:
                    raise ValueError("Existing weight changed")
                pos = end
            if pos != len(piece):
                raise ValueError("Bad weight boundary")
        constants = {
            key: resolver.constants[key].build()
            for key in requirements(g2)
            if key.startswith(("model.hc.", "model.gdn.", "model.rotary.mask_", "model.ple."))
            and key in resolver.constants
        }
        checkpoint = sdk._Checkpoint(constants.__getitem__, graphs, work)
        entries = [sdk._export_graph(g, checkpoint, writer, output, work) for g in graphs]
        for g in graphs:
            for r in g.weight_requirements:
                if r.transform_id in known and sizes[known[r.transform_id]] != r.byte_size:
                    raise ValueError("Weight size mismatch")
        new = [
            {"hash": hex(key), "size": span.size, "offset": span.offset, "align": 64}
            for key, span in writer.ranges.items()
            if key not in sizes
        ]
        needed = {int(h, 16) for e in entries for h in e["sub_models"][0]["weight_hashes"]}
        if needed - sizes.keys() - writer.ranges.keys():
            raise ValueError("Unbound target weights")
        extra = {
            "format_version": 1,
            "binary_file": "weights.bin",
            "binary_size": stream.tell(),
            "graphs": [],
            "weights": new,
        }
        (output / "weights.bin.json").write_text(json.dumps(extra, indent=2))
        print("Weights", len(needed), "supplement", len(new), stream.tell(), flush=True)
