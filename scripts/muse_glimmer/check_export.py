"""Check exported files and shared cache contracts on a host without an XH2."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open


def load_port_map(path):
    try:
        from tiiny_example.common.runtime.ports import PortMap
    except ImportError:
        from tiiny_export.vendor.tiiny_example.tiiny_example.common.runtime.ports import PortMap
    return PortMap.from_file(path)


def packed_values(port):
    packed = [
        layout
        for _, key, _ in port.cache_ports
        if (layout := port.cache_layouts.get(key)) and layout.get("role") == "v"
    ]
    if any(layout.get("pack_axis") != 2 or (layout.get("strides") or [])[-2:] != [128, 1] for layout in packed):
        raise ValueError("Unexpected packed V layout")
    return len(packed)


def check_weights(manifest, graphs):
    package = json.loads(manifest.read_text())
    size = (manifest.parent / package["binary_file"]).stat().st_size
    if size <= 0 or size != package["binary_size"]:
        raise ValueError(f"Truncated weight package for {manifest}")
    if {item["file"] for item in package["graphs"]} != {path.name for path in graphs}:
        raise ValueError(f"Wrong graphs in {manifest}")
    if any(not path.is_file() or path.stat().st_size == 0 for path in graphs):
        raise ValueError("Missing compiled Muse graph")
    hashes = set()
    for item in package["weights"]:
        start, length = item["offset"], item["size"]
        if start < 0 or length <= 0 or start + length > size or start % item["align"]:
            raise ValueError(f"Invalid weight range in {manifest}")
        hashes.add(item["hash"])
    for graph in package["graphs"]:
        for sub in graph["sub_models"]:
            if set(sub["weight_hashes"]) - hashes:
                raise ValueError(f"Missing weights for {graph['file']}")
    return size


def check_ports(prefill, decode, vision, context):
    if vision.logical_inputs != ("pixel_values",) or vision.logical_outputs != ("image_embeds",):
        raise ValueError("Unexpected Muse vision ports")
    if vision.input_specs["pixel_values"]["shape"] != [1, 1024, 1216]:
        raise ValueError("Unexpected image patch dimensions")
    for port, width in ((prefill, 256), (decode, 1)):
        if port.logical_inputs != ("hidden", "past", "current", "mask") or port.logical_outputs != ("logits",):
            raise ValueError("Unexpected Muse decoder ports")
        if port.input_specs["hidden"]["shape"] != [1, width, 6656]:
            raise ValueError("Unexpected Muse decoder input shape")
        if port.input_specs["mask"]["shape"] != [1, 1, width, ((2048 + width - 1 + 15) // 16) * 16]:
            raise ValueError("Unexpected Muse sliding mask shape")
        if any(spec["shape"][2] != context for _, _, spec in port.cache_ports):
            raise ValueError("Decoder cache lengths differ from config.json")
    if len(prefill.cache_bindings(decode)) != 104:
        raise ValueError("Expected two shared caches for each of 52 layers")


def check_draft(root, draft, context, packages):
    from .dflash_cache import WIDTHS, G

    if {name: sorted(map(int, buckets)) for name, buckets in draft["graphs"].items()} != WIDTHS:
        raise ValueError("Incomplete DFlash-2 graph set")
    for component, buckets in draft["graphs"].items():
        for width, spec in buckets.items():
            w = int(width)
            packages.setdefault("assistant" if component == "assistant" else "llm", []).append(root / spec["path"])
            port = load_port_map(root / spec["ports"])
            if any(meta["shape"][2] != context for _, _, meta in port.cache_ports):
                raise ValueError(f"{component} cache length differs from config.json")
            counts = {
                "draft_prefill": (104, len(G)),
                "verify": (78 + 26 * w, len(G) * w),
                "rolling": (104 * w, len(G) * w),
                "repair": (2 * len(G), len(G)),
            }.get(component)
            if counts is None:
                if port.cache_ports:
                    raise ValueError(f"{component} must not bind target caches")
                continue
            if len(port.cache_ports) != counts[0] or packed_values(port) != counts[1]:
                raise ValueError(f"Unexpected cache ports in {component}[{w}]")
    with safe_open(root / draft["tokens"], framework="pt") as f:
        tokens = f.get_tensor("tokens")
    if tuple(tokens.shape) != (49152,) or str(tokens.dtype) != "torch.int64":
        raise ValueError("Unexpected DFlash-2 shortlist")
    if len(set(tokens.tolist())) != 49152 or int(tokens.min()) < 0 or int(tokens.max()) >= 202048:
        raise ValueError("Invalid DFlash-2 shortlist ids")
    with safe_open(root / draft["codebooks"], framework="pt") as f:
        if set(f.keys()) != {"predecessor_codebook", "successor_codebook"}:
            raise ValueError("Unexpected DFlash-2 codebooks")
        for key in f.keys():
            table = f.get_slice(key)
            if table.get_shape() != [202048, 256] or table.get_dtype() != "F16":
                raise ValueError(f"Unexpected DFlash-2 table {key}")


def check_export(root):
    config = json.loads((root / "config.json").read_text())
    for key, expected in (
        ("num_layers", 52),
        ("sliding_window", 2048),
        ("image_size", 448),
        ("prefill_length", 256),
    ):
        if config[key] != expected:
            raise ValueError(f"Unexpected {key}")
    context = config["context_length"]
    if not 2304 <= context <= 262144 or context % 64:
        raise ValueError("Invalid Glimmer context")
    packages = {
        "llm": [root / config[f"{mode}_path"] for mode in ("prefill", "decode")],
        "vision_encoder": [root / config["vision_path"]],
    }
    if "dflash2" in config:
        check_draft(root, config["dflash2"], context, packages)
    for component, graphs in packages.items():
        size = check_weights(root / config["weight_manifests"][component], graphs)
        print(f"{component}: {size:,} bytes")
    ports = [load_port_map(root / config[f"{mode}_ports_path"]) for mode in ("prefill", "decode", "vision")]
    check_ports(*ports, context)
    if "dflash2" in config and packed_values(ports[0]) != 13:
        raise ValueError("DFlash-2 needs 13 packed global V caches")
    tokenizer_dir = root / config["tokenizer_dir"]
    for file in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        if not (tokenizer_dir / file).is_file():
            raise ValueError(f"Missing tokenizer or processor file {file}")
    with safe_open(root / config["embedding_path"], framework="pt") as weights:
        table = weights.get_slice("weight")
        if table.get_shape() != [202048, 6656] or table.get_dtype() != "F16":
            raise ValueError("Incorrect host embedding table")
    print(f"Validated {sum(map(len, packages.values()))} graphs, {context} tokens and 104 shared caches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    check_export(parser.parse_args().model_dir)
