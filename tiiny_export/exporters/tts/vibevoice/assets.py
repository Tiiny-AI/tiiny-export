"""Checkpoint-derived host assets for the VibeVoice runtime package."""

import json
import math
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from .specs import DIFFUSION_STEPS


def diffusion_scheduler_config(config):
    head = config["diffusion_head_config"]
    return dict(
        scheduler_class="DPMSolverMultistepScheduler",
        num_train_timesteps=head["ddpm_num_steps"],
        beta_schedule="squaredcos_cap_v2" if head["ddpm_beta_schedule"] == "cosine" else head["ddpm_beta_schedule"],
        prediction_type=head["prediction_type"],
        solver_order=2,
        algorithm_type="dpmsolver++",
        solver_type="midpoint",
        lower_order_final=True,
        timestep_spacing="linspace",
        steps_offset=0,
        num_inference_steps=head["ddpm_num_inference_steps"],
    )


def export_runtime_assets(model_dir: str, output_dir: str) -> None:
    source, target = Path(model_dir), Path(output_dir)
    metadata = target / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    processor = json.loads((source / "preprocessor_config.json").read_text())
    for name in ("config.json", "preprocessor_config.json"):
        shutil.copy2(source / name, metadata / name)

    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    scalars = {}
    for name in ("speech_scaling_factor", "speech_bias_factor"):
        key = f"model.{name}"
        with safe_open(source / index[key], framework="pt") as shard:
            scalars[name] = float(shard.get_tensor(key).float().item())
    if not all(math.isfinite(value) for value in scalars.values()) or scalars["speech_scaling_factor"] <= 0:
        raise ValueError("Invalid checkpoint speech latent normalization")
    (metadata / "latent_normalization.json").write_text(json.dumps(scalars, indent=2) + "\n")

    embedding_key = "model.language_model.embed_tokens.weight"
    with safe_open(source / index[embedding_key], framework="pt") as shard:
        save_file({"weight": shard.get_tensor(embedding_key).half().contiguous()}, target / "embeddings.safetensors")

    tokenizer_source = (
        str(source) if (source / "tokenizer.json").is_file() else processor["language_model_pretrained_name"]
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=Path(tokenizer_source).exists())
    tokens = ["<|vision_start|>", "<|vision_end|>", "<|vision_pad|>"]
    tokenizer.add_special_tokens({"additional_special_tokens": tokens})
    ids = {
        name: tokenizer.convert_tokens_to_ids(token)
        for name, token in zip(("speech_start_id", "speech_end_id", "speech_diffusion_id"), tokens)
    }
    ids["eos_id"] = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if any(value is None or value < 0 or value >= config["decoder_config"]["vocab_size"] for value in ids.values()):
        raise ValueError("Tokenizer special IDs do not fit the checkpoint embedding")
    tokenizer.save_pretrained(target / "tokenizer")
    (metadata / "special_tokens.json").write_text(json.dumps(ids, indent=2) + "\n")

    scheduler = diffusion_scheduler_config(config)
    scheduler["num_inference_steps"] = DIFFUSION_STEPS
    (metadata / "scheduler.json").write_text(json.dumps(scheduler, indent=2) + "\n")
