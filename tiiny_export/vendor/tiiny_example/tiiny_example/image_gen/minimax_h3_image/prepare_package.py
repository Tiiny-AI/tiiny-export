"""Prepare a portable runtime config from the MiniMax compile batch, without transfer."""

import argparse
import json
import os
import shutil
from pathlib import Path

from .resolution import RESOLUTION_PRESETS


def make_config(jobs, vae_config, sigmas):
    artifacts = {
        name: {}
        for name in (
            "text_encoder",
            "conditioning",
            "image_projection",
            "denoiser",
            "vae",
        )
    }
    sources = {}
    for job in jobs:
        name = "vae" if job["component"] == "vae_decode" else job["component"]
        if name not in artifacts:
            continue
        if name == "vae":
            if (job["width"], job["height"]) != (256, 256):
                continue
            key = "256"
        elif name in ("text_encoder", "conditioning"):
            key = "256"
        else:
            key = job["key"].rsplit("_i", 1)[1]
        filename = Path(job["onnx"]).stem + ".hmm"
        relative = "models/" + filename
        artifacts[name][key] = relative
        sources[relative] = Path(job.get("hmm") or Path(job["directory"]) / "build_v2/hmm" / filename)
    config = {
        "schema_version": 1,
        "model_type": "minimax_h3_image",
        "width": 1024,
        "height": 1024,
        "image_sizes": [f"{w}:{h}" for sizes in RESOLUTION_PRESETS.values() for w, h in sizes.values()],
        "tokenizer": "tokenizer",
        "token_embedding": "token_embedding.npy",
        "text_config": "text_config.json",
        "text_encoder": {
            "sequence_length": 256,
            "hidden_size": 5120,
            "num_layers": 50,
            "feature_boundary": "pre_final_norm",
        },
        "dit": {
            "hidden_size": 5376,
            "head_dim": 128,
            "rope_freq_dim": 16,
            "rope_theta": 10000,
            "token_order": ["text", "image"],
            "pdd_heads": 6,
            "residual_scale": 1024,
        },
        "vae": {
            "layout": "tiled_host",
            "latent_channels": 24,
            "compression_ratio": 16,
            "window_size": 256,
            "min_overlap": 64,
            "latents_mean": vae_config["latents_mean"],
            "latents_std": vae_config["latents_std"],
            "pixel_mean": [0.485, 0.456, 0.406],
            "pixel_std": [0.229, 0.224, 0.225],
        },
        "sampling": {"steps": 6, "sigmas": sigmas},
        "artifacts": artifacts,
        "precision": {
            "text_encoder": 4,
            "conditioning": 8,
            "image_projection": 4,
            "denoiser": 4,
            "denoiser_sensitive": 8,
            "vae": 8,
        },
    }
    return config, sources


def link_or_copy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.samefile(source):
            return
        raise FileExistsError(f"Refusing to overwrite a different artifact: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_package(build_dir, output_dir, weights_dir, text_encoder_dir, allow_incomplete=False):
    build, output = Path(build_dir), Path(output_dir)
    weights, text = Path(weights_dir), Path(text_encoder_dir)
    state = json.loads((build / "state.json").read_text())
    jobs = [dict(job) for job in state["jobs"]]
    tile_path = build / "vae_tile256/reused.json"
    if tile_path.is_file():
        tile = json.loads(tile_path.read_text())
        jobs = [job for job in jobs if job["component"] != "vae_decode"]
        jobs.append(dict(tile, directory=str(build / "vae_tile256")))
    recovery_path = build / "text_encoder_t256/recovery.json"
    if recovery_path.is_file():
        recovery = json.loads(recovery_path.read_text())
        if recovery.get("status") == "complete":
            next(job for job in jobs if job["component"] == "text_encoder").update(
                status="complete", hmm=recovery["hmm"]
            )
    vae = json.loads((weights / "vae/config.json").read_text())
    sampling = json.loads((weights / "pdd_config.json").read_text())
    config, sources = make_config(jobs, vae, sampling["sigmas"])
    ready = set()
    for job in jobs:
        compiled_path = Path(job["directory"]) / "build_v2" / f"compile_{job['component']}.json"
        compiled = json.loads(compiled_path.read_text()) if compiled_path.is_file() else {}
        if job.get("status") == "complete" or compiled.get("status") == "complete":
            ready.add(Path(job["onnx"]).stem + ".hmm")
    missing = [relative for relative, source in sources.items() if not source.is_file() or source.name not in ready]
    if missing and not allow_incomplete:
        raise FileNotFoundError("Compile batch is incomplete:\n" + "\n".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    for relative, source in sources.items():
        if relative not in missing:
            link_or_copy(source, output / relative)
    embedding = build / "text_encoder_t256/token_embedding.npy"
    link_or_copy(embedding, output / "token_embedding.npy")
    shutil.copytree(weights / "tokenizer", output / "tokenizer", dirs_exist_ok=True)
    text_config = json.loads((text / "config.json").read_text())
    (output / "text_config.json").write_text(json.dumps(text_config.get("text_config", text_config), indent=2) + "\n")
    config.update(
        package_status="incomplete" if missing else "complete",
        missing_artifacts=missing,
    )
    temporary = output / "config.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    temporary.replace(output / "config.json")
    return {
        "package_dir": str(output),
        "status": config["package_status"],
        "ready_artifacts": len(sources) - len(missing),
        "total_artifacts": len(sources),
        "missing_artifacts": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        required=True,
        help="Original MiniMax-H3-Image checkpoint directory",
    )
    parser.add_argument("--text-encoder-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Stage only completed HMMs; record missing ones",
    )
    print(json.dumps(prepare_package(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
