"""Schema 3 static-graph execution with CPU Euler/CFG orchestration."""

import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import Closeable
from tiiny_example.image_gen.common.graph import load_graph_session

from .cached_text import PrefillTextSession
from .preprocessing import TimestepEmbedding, dit_rope, schedule, text_encoder_inputs
from .resolution import resolve_image_size
from .tiled_vae import select_vae_tile, tiled_decode


logger = get_logger(__name__)


def load_session(path, weight_manager):
    session = load_graph_session(path, weight_manager)
    if any("kcache_input" in name for name in session.input_names):
        try:
            return PrefillTextSession(session)
        except BaseException:
            session.close()
            raise
    return session


def _sinusoidal_time_features(timestep, dim=256):
    half = dim // 2
    frequency = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = torch.tensor(float(timestep), dtype=torch.float64) * frequency
    return torch.cat((phase.cos(), phase.sin()), -1).float()[None].half()


def _craft_joint_inputs(context, valid_length, latent_height, latent_width, max_h, max_w, joint_length, dim):
    image_tokens = latent_height * latent_width
    positions = torch.zeros((joint_length, 4), dtype=torch.int32)
    h_idx = torch.arange(image_tokens, dtype=torch.int32) // latent_width
    w_idx = torch.arange(image_tokens, dtype=torch.int32) % latent_width
    positions[:image_tokens, 1] = valid_length
    positions[:image_tokens, 2] = 2 * h_idx - (latent_height - 1) + (max_h - 1)
    positions[:image_tokens, 3] = 2 * w_idx - (latent_width - 1) + (max_w - 1)
    text_idx = torch.arange(valid_length, dtype=torch.int32)
    positions[image_tokens : image_tokens + valid_length, 1] = text_idx
    positions[image_tokens : image_tokens + valid_length, 2] = max_h - 1
    positions[image_tokens : image_tokens + valid_length, 3] = max_w - 1

    text_tokens = torch.zeros((1, joint_length, dim), dtype=torch.float16)
    text_tokens[0, image_tokens : image_tokens + valid_length] = context[0, :valid_length]
    image_mask = torch.zeros((1, joint_length, 1), dtype=torch.float16)
    image_mask[0, :image_tokens, 0] = 1.0
    joint_mask = torch.full((1, 1, 1, joint_length), -65504.0, dtype=torch.float16)
    joint_mask[0, 0, 0, : image_tokens + valid_length] = 0.0
    return text_tokens, image_mask, positions, joint_mask


class MOSSImageModel(Closeable):
    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        self.root = Path(model_dir)
        self.config = json.loads((self.root / "config.json").read_text())
        self.layout = self.config.get("dit", {}).get("layout")
        if self.config.get("schema_version") != 3 or self.layout not in ("joint_tokens", "image_text_tokens"):
            raise ValueError("MOSS Image runtime requires a schema 3 package")
        if self.config.get("weight_owners"):
            raise ValueError("MOSS Image runtime requires weight_manifests or self-contained HMM graphs")
        resolve_image_size(self.config)
        import tiiny_runtime

        self.text_config = json.loads((self.root / self.config["text_config"]).read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(self.root / self.config["tokenizer"], local_files_only=True)
        emb_path = self.root / self.config["token_embedding"]
        if emb_path.suffix == ".safetensors":
            from ..common.text import load_embedding

            self.embedding = load_embedding(emb_path).half()
        else:
            self.embedding = torch.from_numpy(np.load(emb_path, mmap_mode="c"))
        time_emb_rel = self.config.get("time_embedding")
        self.time_embedding = TimestepEmbedding(self.root / time_emb_rel) if time_emb_rel else None
        self.weight_manifests = self.config.get("weight_manifests") or {}
        self.weight_manager = weight_manager if weight_manager is not None else tiiny_runtime.WeightManager(0)
        self._resources = ExitStack()
        if weight_manager is None:
            self._resources.callback(self.weight_manager.close)
        self._installed_weights = set()
        self.sessions = {}
        self.timings = {}
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.root, time.perf_counter() - started)

    def _ensure_weights(self, component):
        rel = self.weight_manifests.get(component)
        if not rel:
            return
        path = (self.root / rel).resolve()
        if path in self._installed_weights:
            return
        import tiiny_runtime

        with tiiny_runtime.WeightPackage(str(path)) as package:
            package.install(self.weight_manager, package.hashes)
        self._installed_weights.add(path)

    def _load(self, component, relative_path):
        if relative_path not in self.sessions:
            self._ensure_weights(component)
            logger.info("Loading %s", relative_path)
            self.sessions[relative_path] = load_session(self.root / relative_path, self.weight_manager)
            self._resources.callback(self.sessions[relative_path].close)
        return self.sessions[relative_path]

    def _artifact_path(self, component, key):
        mapping = self.config["artifacts"][component]
        for candidate in (key, f"dynamic_{key}"):
            if candidate in mapping:
                return mapping[candidate]
        if len(mapping) == 1:
            return next(iter(mapping.values()))
        raise KeyError(f"Missing artifact {component}[{key!r}]")

    def _run(self, component, bucket=None, *, image_size=None, **inputs):
        if component == "vae":
            key = f"{image_size[0]}:{image_size[1]}"
        elif component == "text_encoder":
            key = str(self.config["text_encoder"]["input_sequence_length"])
        else:
            key = str(bucket)
        session = self._load(component, self._artifact_path(component, key))
        started = time.monotonic()
        result = session.run_named(inputs)
        self.timings[component] = self.timings.get(component, 0.0) + time.monotonic() - started
        return result

    def encode_prompt(self, prompt):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        ids = self.tokenizer(rendered, truncation=False)["input_ids"]
        maximum = max(self.config["text_lengths"])
        if len(ids) > maximum:
            raise ValueError(f"Prompt has {len(ids)} tokens including its template; maximum is {maximum}")
        bucket = next(length for length in sorted(self.config["text_lengths"]) if len(ids) <= length)
        inputs = text_encoder_inputs(ids, self.embedding, self.text_config, bucket)
        if self.layout == "image_text_tokens":
            key = str(self.config["text_encoder"]["input_sequence_length"])
            session = self._load("text_encoder", self._artifact_path("text_encoder", key))
            if not isinstance(session, PrefillTextSession):
                attn = torch.full((1, 1, bucket, bucket), -65504.0, dtype=torch.float16)
                valid_cols = torch.arange(bucket) < len(ids)
                rows = torch.arange(bucket)[:, None]
                cols = torch.arange(bucket)[None, :]
                attn[0, 0] = torch.where((cols <= rows) & valid_cols[None, :], 0.0, -65504.0)
                inputs["attention_mask"] = attn
                zero_states = {}
                for name in session.input_names:
                    if name.startswith("past_recurrent_state_"):
                        key = (session.input_shape(name), session.input_dtype(name))
                        if key not in zero_states:
                            zero_states[key] = torch.zeros(key[0], dtype=key[1])
                        inputs[name] = zero_states[key]
            started = time.monotonic()
            out = session.run_named(inputs)
            self.timings["text_encoder"] = self.timings.get("text_encoder", 0.0) + time.monotonic() - started
            features = out["text_features"] if isinstance(session, PrefillTextSession) else out["text_tokens"]
            return features, len(ids), bucket
        features = self._run("text_encoder", **inputs)["text_features"]
        return features, len(ids), bucket

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        *,
        negative_prompt="",
        steps=None,
        guidance_scale=None,
        seed=42,
        initial_latents=None,
        width=None,
        height=None,
        vae_tile_size=None,
    ):
        """Generate at an exported width/height in output pixels; both overrides are required together."""
        started = time.perf_counter()
        self.timings = {}
        pixel_width, pixel_height = resolve_image_size(self.config, width, height)
        vae_settings = self.config["vae"]
        select_vae_tile(vae_settings, pixel_width, pixel_height, vae_tile_size)
        latent_height, latent_width = pixel_height // 16, pixel_width // 16
        image_length = latent_height * latent_width
        is_craft = self.layout == "image_text_tokens"
        image_bucket = None
        if not is_craft:
            image_bucket = next(
                (
                    size
                    for size in sorted(map(int, self.config["artifacts"]["image_projection"]))
                    if size >= image_length
                ),
                None,
            )
            if image_bucket is None:
                raise ValueError(f"No image-projection bucket fits {image_length} image tokens")
        settings = self.config["sampling"]
        steps = settings["steps"] if steps is None else steps
        guidance = settings["guidance_scale"] if guidance_scale is None else guidance_scale
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(guidance):
            raise ValueError("guidance_scale must be finite")
        contexts = [self.encode_prompt(prompt)]
        if guidance != 1.0:
            contexts.append(self.encode_prompt(negative_prompt))
        conditions = []
        max_h = max(int(size.split(":")[1]) // 16 for size in self.config["image_sizes"])
        max_w = max(int(size.split(":")[0]) // 16 for size in self.config["image_sizes"])
        active_tokens_input = self.config["dit"].get("active_tokens_input", "active_tokens")
        for context, length, bucket in contexts:
            valid_length = image_length + length
            joint_length = next(
                (size for size in sorted(self.config["dit"]["sequence_lengths"]) if size >= valid_length), None
            )
            if joint_length is None:
                raise ValueError(f"No DiT total-token bucket fits {image_length} image + {length} text tokens")
            if is_craft:
                text_tokens, image_mask, positions, joint_mask = _craft_joint_inputs(
                    context,
                    length,
                    latent_height,
                    latent_width,
                    max_h,
                    max_w,
                    joint_length,
                    self.config["dim"],
                )
                conditions.append(
                    (
                        joint_length,
                        text_tokens,
                        image_mask,
                        positions,
                        joint_mask,
                        torch.as_tensor([valid_length], dtype=torch.int32),
                    )
                )
                continue
            cos, sin = dit_rope(
                latent_height, latent_width, length, bucket, self.config["head_dim"], self.config["rope_base"]
            )
            text_mask = torch.zeros((1, 1, 1, bucket), dtype=torch.float16)
            text_mask[..., length:] = -torch.inf
            text = self._run(
                "text_projection",
                bucket,
                encoder_hidden_states=context,
                cos=cos[:, image_length:],
                sin=sin[:, image_length:],
                text_attention_mask=text_mask,
            )
            context = text["text_tokens"][:, :length].clone()
            padding = (0, 0, 0, 0, 0, joint_length - valid_length)
            cos = F.pad(cos[:, :valid_length], padding, value=1)
            sin = F.pad(sin[:, :valid_length], padding)
            joint_mask = torch.zeros((1, 1, 1, joint_length), dtype=torch.float16)
            joint_mask[..., valid_length:] = -torch.inf
            conditions.append((context, joint_length, cos, sin, joint_mask))
        shape = (1, self.config["latent_channels"], latent_height, latent_width)
        if initial_latents is None:
            gen = torch.Generator("cpu").manual_seed(seed)
            latents = torch.randn(shape, generator=gen, dtype=torch.float32)
        else:
            latents = torch.as_tensor(initial_latents, dtype=torch.float32).clone()
            if tuple(latents.shape) != shape:
                raise ValueError(f"Initial latent shape must be {shape}")
        timesteps, sigmas = schedule(
            steps, settings["shift"], settings["training_shift"], settings["num_train_timesteps"]
        )
        for index, timestep in enumerate(timesteps):
            latent_tokens = latents.half().reshape(1, self.config["latent_channels"], image_length).transpose(1, 2)
            if is_craft:
                time_features = _sinusoidal_time_features(timestep)
                predictions = []
                for branch, cond in enumerate(conditions):
                    bucket, text_tokens, image_mask, positions, joint_mask, active_tokens = cond
                    uncond_skip = bool(branch and settings.get("uncond_skip_layers"))
                    component = "transformer_uncond" if uncond_skip else "transformer"
                    padded_latents = F.pad(latent_tokens, (0, 0, 0, bucket - image_length))
                    output = self._run(
                        component,
                        bucket,
                        image_latents=padded_latents,
                        text_tokens=text_tokens,
                        image_mask=image_mask,
                        position_ids=positions,
                        time_features=time_features,
                        joint_attention_mask=joint_mask,
                        **{active_tokens_input: active_tokens},
                    )["velocity_tokens"]
                    velocity = output[:, :image_length].transpose(1, 2).float().reshape(shape)
                    if not torch.isfinite(velocity).all():
                        raise FloatingPointError(f"Nonfinite DiT output at step {index}, branch {branch}")
                    predictions.append(velocity)
            else:
                time_embedding = self.time_embedding(timestep)
                latent_tokens = F.pad(latent_tokens, (0, 0, 0, image_bucket - image_length))
                img_out = self._run("image_projection", image_bucket, latent_tokens=latent_tokens)
                image = img_out["image_tokens"][:, :image_length]
                predictions = []
                for branch, (context, bucket, cos, sin, joint_mask) in enumerate(conditions):
                    component = "transformer_uncond" if branch and settings["uncond_skip_layers"] else "transformer"
                    joint = torch.cat((image, context), dim=1)
                    joint = F.pad(joint, (0, 0, 0, bucket - joint.shape[1]))
                    output = self._run(
                        component,
                        bucket,
                        joint_tokens=joint,
                        time_embeds=time_embedding,
                        cos=cos,
                        sin=sin,
                        joint_attention_mask=joint_mask,
                    )["velocity_tokens"]
                    velocity = output[:, :image_length].transpose(1, 2).float().reshape(shape)
                    if not torch.isfinite(velocity).all():
                        raise FloatingPointError(f"Nonfinite DiT output at step {index}, branch {branch}")
                    predictions.append(velocity)
            prediction = predictions[0]
            if len(predictions) == 2:
                prediction = predictions[1] + float(guidance) * (prediction - predictions[1])
            latents = latents + (sigmas[index + 1] - sigmas[index]) * prediction
            logger.info("Denoise %d/%d (t=%.3f)", index + 1, len(timesteps), float(timestep))
        packed_latents = latents.half()

        def decode_tile(value, key):
            edge = int(key.split(":")[0])
            return self._run("vae", image_size=(edge, edge), latents=value)["sample"]

        sample = tiled_decode(packed_latents, vae_settings, decode_tile, vae_tile_size)
        if not torch.isfinite(sample).all():
            raise FloatingPointError("Nonfinite VAE output")
        pixels = ((sample[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().numpy()
        image = Image.fromarray(pixels)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image, latents

    def close(self) -> None:
        self._resources.close()
        self.sessions.clear()
        self._installed_weights.clear()
