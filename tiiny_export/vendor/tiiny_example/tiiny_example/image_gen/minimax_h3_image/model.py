"""Full-prefill text encoder, six PDD steps, and native overlapping VAE tiles."""

import json
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.weights import installed_weights
from tiiny_example.image_gen.common.graph import load_graph_session

from .preprocessing import (
    build_adaln_selector,
    denormalize_latents,
    dit_rope,
    dit_rope_schema8,
    key_mask,
    pack_dit_tokens,
    pad_rows,
    patchify_latents,
    pixels_to_image,
    select_pdd_velocity,
    stitch_vae_tiles,
    text_encoder_inputs,
    text_mrope_inputs,
    timestep_features,
    unpatchify_latents,
    vae_window_axis,
)
from .resolution import resolve_profile


logger = get_logger(__name__)


def load_config(model_dir):
    config = json.loads((Path(model_dir) / "config.json").read_text())
    schema = config.get("schema_version")
    if schema not in (1, 8) or config.get("model_type") != "minimax_h3_image":
        raise ValueError("Expected a schema 1 or schema 8 minimax_h3_image model package")
    if schema == 8:
        if config.get("execution", {}).get("mode") != "dynamic_prefix_v1":
            raise ValueError("MiniMax schema 8 requires dynamic_prefix_v1 execution")
        sigmas = torch.tensor(config["sampling"]["sigmas"], dtype=torch.float32)
        if sigmas.shape != (7,) or not torch.isfinite(sigmas).all():
            raise ValueError("MiniMax schema 8 requires 7 finite sampling sigmas")
        return config
    text = config["text_encoder"]
    if text.get("feature_boundary") != "pre_final_norm" or text.get("num_layers") != 50:
        raise ValueError("MiniMax requires text hidden_states[50], before the final norm")
    if config["dit"].get("token_order") != ["text", "image"] or config["dit"].get("pdd_heads") != 6:
        raise ValueError("Expected text-first DiT tokens and all six PDD heads")
    if config["vae"].get("layout") not in ("full_image_native_windows", "tiled_host"):
        raise ValueError("Expected a VAE layout preserving native windows")
    if config["vae"].get("window_size") != 256 or config["vae"].get("min_overlap") != 64:
        raise ValueError("VAE geometry must match the original 256px/64px minimum-overlap model")
    sigmas = torch.tensor(config["sampling"]["sigmas"], dtype=torch.float32)
    if (
        sigmas.shape != (7,)
        or not torch.isfinite(sigmas).all()
        or sigmas[0] != 1
        or sigmas[-1] != 0
        or not torch.all(sigmas[:-1] > sigmas[1:])
    ):
        raise ValueError("This distilled checkpoint requires its fixed six-step descending sigma grid")
    return config


def artifact_path(config, component, profile):
    if config.get("schema_version") == 8:
        if component.startswith("text_encoder"):
            key = str(profile.text_sequence_length)
        elif component == "image_projection":
            key = str(config["execution"]["projection_tile"])
        elif component in ("vae_decode", "vae_encode"):
            key = str(config["vae"]["window_size"])
        else:
            key = str(profile.image_token_capacity)
        return config["artifacts"][component][key]
    if component in ("text_encoder", "conditioning"):
        key = str(profile.text_sequence_length)
    elif component == "vae":
        key = "256" if config["vae"].get("layout") == "tiled_host" else f"{profile.width}:{profile.height}"
    else:
        key = str(profile.image_token_capacity)
    return config["artifacts"][component][key]


def check_package(model_dir, width=None, height=None, *, cached_text=False):
    root = Path(model_dir)
    config = load_config(root)
    profile = resolve_profile(config, width, height)
    if config.get("schema_version") == 8:
        components = [
            "image_projection",
            *[p["component"] for p in config["dit"]["parts"]],
            "vae_decode",
        ]
        assets = []
        if not cached_text:
            components = [p["component"] for p in config["text_encoder"]["parts"]] + components
            assets = [config["token_embedding"], config["text_config"], config["tokenizer"]]
        paths = (
            [artifact_path(config, c, profile) for c in components]
            + [config["weight_manifests"][c] for c in components]
            + assets
        )
        missing = [str(root / path) for path in paths if not (root / path).exists()]
        return {
            "ready": not missing,
            "width": profile.width,
            "height": profile.height,
            "image_tokens": profile.image_tokens,
            "image_token_capacity": profile.image_token_capacity,
            "text_sequence_length": profile.text_sequence_length,
            "joint_sequence_length": profile.image_token_capacity,
            "missing": missing,
            "execution_scope": "cached text -> RGB" if cached_text else "prompt -> RGB",
        }
    components = ["conditioning", "image_projection", "denoiser", "vae"]
    assets = []
    if not cached_text:
        components.insert(0, "text_encoder")
        assets = [config["token_embedding"], config["text_config"], config["tokenizer"]]
    paths = [artifact_path(config, component, profile) for component in components] + assets
    missing = [str(root / path) for path in paths if not (root / path).exists()]
    return {
        "ready": not missing,
        "width": profile.width,
        "height": profile.height,
        "image_tokens": profile.image_tokens,
        "image_token_capacity": profile.image_token_capacity,
        "joint_sequence_length": profile.sequence_length,
        "missing": missing,
        "execution_scope": "cached text -> RGB" if cached_text else "prompt -> RGB",
    }


class MiniMaxH3ImageModel:
    def __init__(self, model_dir: str | Path, weight_manager=None, *, session_factory=None) -> None:
        started = time.perf_counter()
        self.root = Path(model_dir)
        self.config = load_config(self.root)
        self._factory = session_factory or partial(load_graph_session, check_finite=True)
        self._default_factory = session_factory is None
        self._manager = weight_manager
        self._owns_manager = weight_manager is None
        self._sessions = {}
        self._active_resolution = None
        self.tokenizer = self.embedding = self.text_config = None
        self.timings, self.last_result, self.load_seconds = {}, {}, {}
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.root, time.perf_counter() - started)

    def _load(self, component, profile):
        relative = artifact_path(self.config, component, profile)
        if component not in self._sessions:
            if self._manager is None and self._default_factory:
                import tiiny_runtime

                self._manager = tiiny_runtime.WeightManager(0)
            started = time.perf_counter()
            self._sessions[component] = self._factory(self.root / relative, self._manager)
            self.load_seconds[component] = time.perf_counter() - started
        return self._sessions[component]

    def _run(self, component, profile, **inputs):
        session = self._load(component, profile)
        started = time.perf_counter()
        result = session.run_named(inputs)
        elapsed = time.perf_counter() - started
        current = self.timings.setdefault(component, {"calls": 0, "wall_seconds": 0.0, "kernel_seconds": 0.0})
        current["calls"] += 1
        current["wall_seconds"] += elapsed
        current["kernel_seconds"] += session.kernel_seconds
        return result

    def encode_prompt(self, prompt, profile):
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.root / self.config["tokenizer"], local_files_only=True)
            self.embedding = torch.from_numpy(np.load(self.root / self.config["token_embedding"], mmap_mode="c"))
            self.text_config = json.loads((self.root / self.config["text_config"]).read_text())
        # H3 uses raw prompt tokens, without a chat template or generation marker.
        ids = self.tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
        inputs = text_encoder_inputs(ids, self.embedding, self.text_config, profile.text_sequence_length)
        features = self._run("text_encoder", profile, **inputs)["text_features"]
        return features, len(ids)

    def generate(
        self,
        prompt="",
        *,
        seed=42,
        width=None,
        height=None,
        initial_latents=None,
        cached_text_features=None,
        valid_text_tokens=None,
    ):
        if self.config.get("schema_version") == 8:
            return self._generate_schema8(
                prompt,
                seed=seed,
                width=width,
                height=height,
                initial_latents=initial_latents,
            )
        profile = resolve_profile(self.config, width, height)
        cached = cached_text_features is not None
        checked = check_package(self.root, profile.width, profile.height, cached_text=cached)
        if not checked["ready"]:
            raise FileNotFoundError("Selected profile is missing model assets:\n" + "\n".join(checked["missing"]))
        selected = (profile.width, profile.height, profile.image_token_capacity)
        if self._active_resolution is not None and self._active_resolution != selected:
            # Avoid keeping multiple 20GB DiTs resident on a 48GB device.
            self.close()
        self._active_resolution = selected
        self.timings, self.load_seconds = {}, {}
        started = time.perf_counter()
        if cached:
            if type(valid_text_tokens) is not int:
                raise ValueError("Cached text features require their valid_text_tokens count")
            features = torch.as_tensor(cached_text_features, dtype=torch.float16)
            if features.ndim != 3 or features.shape[0] != 1 or features.shape[-1] != 5120:
                raise ValueError("Cached features must be pre-final-norm [1,text_tokens,5120]")
            features = pad_rows(features, profile.text_sequence_length, valid_text_tokens)
        else:
            features, valid_text_tokens = self.encode_prompt(prompt, profile)
        if features.shape != (1, profile.text_sequence_length, 5120) or not torch.isfinite(features).all():
            raise FloatingPointError("Text encoder returned invalid hidden_states[50]")
        conditioned = self._run(
            "conditioning",
            profile,
            encoder_hidden_states=features,
            attention_mask=key_mask(profile.text_sequence_length, valid_text_tokens),
        )["text_tokens"]
        if initial_latents is None:
            with torch.inference_mode():
                noise = torch.randn(
                    profile.latent_shape,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    dtype=torch.float32,
                )
        else:
            noise = torch.as_tensor(initial_latents, dtype=torch.float32).clone()
            if noise.shape != profile.latent_shape or not torch.isfinite(noise).all():
                raise ValueError(f"Initial normalized latents must be finite {profile.latent_shape}")
        latents = patchify_latents(noise)
        cos, sin = dit_rope(profile, valid_text_tokens)
        sigmas = torch.tensor(self.config["sampling"]["sigmas"], dtype=torch.float32)
        for step in range(6):
            image = self._run(
                "image_projection",
                profile,
                image_tokens=pad_rows(latents, profile.image_token_capacity).half(),
            )["image_embeds"]
            hidden, mask = pack_dit_tokens(conditioned, image, profile, valid_text_tokens)
            heads = self._run(
                "denoiser",
                profile,
                hidden_states=hidden,
                timestep_features=timestep_features(sigmas[step]),
                rope_cos=cos,
                rope_sin=sin,
                attention_mask=mask,
            )["image_velocities"]
            latents += (sigmas[step] - sigmas[step + 1]) * select_pdd_velocity(heads, step, profile)
            if not torch.isfinite(latents).all():
                raise FloatingPointError(f"Nonfinite latent after PDD step {step}")
            logger.info("PDD step %d/%d", step + 1, 6)
        normalized = unpatchify_latents(latents, profile)
        raw = denormalize_latents(normalized, self.config["vae"])
        if self.config["vae"]["layout"] == "tiled_host":
            ys, yo = vae_window_axis(profile.height)
            xs, xo = vae_window_axis(profile.width)
            tiles = []
            for y in ys:
                row = []
                for x in xs:
                    value = self._run(
                        "vae",
                        profile,
                        hidden_states=raw[:, :, y // 16 : y // 16 + 16, x // 16 : x // 16 + 16].half(),
                    )["sample"]
                    if value.shape != (1, 3, 256, 256) or not torch.isfinite(value).all():
                        raise FloatingPointError("Shared VAE tile must return finite [1,3,256,256]")
                    row.append(value.float())
                tiles.append(row)
            sample = stitch_vae_tiles(tiles, yo, xo)
        else:
            sample = self._run("vae", profile, hidden_states=raw.half())["sample"]
        if sample.shape != (1, 3, profile.height, profile.width):
            raise ValueError("Decoded VAE windows must assemble to the requested image dimensions")
        image = pixels_to_image(sample, self.config["vae"])
        elapsed = time.perf_counter() - started
        self.last_result = {
            "width": profile.width,
            "height": profile.height,
            "seed": seed,
            "steps": 6,
            "valid_text_tokens": valid_text_tokens,
            "image_tokens": profile.image_tokens,
            "image_token_capacity": profile.image_token_capacity,
            "elapsed_seconds": elapsed,
            "model_load_seconds": self.load_seconds,
            "components": self.timings,
            "execution_scope": checked["execution_scope"],
            "vae_layout": self.config["vae"]["layout"],
        }
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, elapsed)
        return image, normalized

    def _lookup_embedding_rows(self, token_ids):
        emb_path = self.root / self.config["token_embedding"]
        if emb_path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(emb_path), framework="pt") as f:
                keys = f.keys()
                key = next(
                    (cand for cand in ("weight", "model.language_model.embed_tokens.weight") if cand in keys),
                    keys[0],
                )
                sl = f.get_slice(key)
                rows = [sl[int(tid)].half() for tid in token_ids]
            return torch.stack(rows, dim=0)
        if self.embedding is None:
            self.embedding = torch.from_numpy(np.load(emb_path, mmap_mode="c"))
        return self.embedding[token_ids].half()

    def _run_schema8_isolated(self, component, bucket_key, **inputs):
        import tiiny_runtime

        relative = self.config["artifacts"][component][str(bucket_key)]
        manifest = self.config["weight_manifests"][component]
        started = time.perf_counter()
        with ExitStack() as resources:
            mgr = tiiny_runtime.WeightManager(0)
            resources.callback(mgr.close)
            resources.enter_context(installed_weights(self.root / manifest, mgr))
            load_start = time.perf_counter()
            session = self._factory(self.root / relative, mgr)
            if hasattr(session, "close"):
                resources.callback(session.close)
            self.load_seconds[component] = self.load_seconds.get(component, 0.0) + time.perf_counter() - load_start
            result = session.run_named(inputs)
        elapsed = time.perf_counter() - started
        current = self.timings.setdefault(component, {"calls": 0, "wall_seconds": 0.0, "kernel_seconds": 0.0})
        current["calls"] += 1
        current["wall_seconds"] += elapsed
        current["kernel_seconds"] += session.kernel_seconds
        return result

    def _load_schema8_persistent(self, component, bucket_key):
        if component not in self._sessions:
            import tiiny_runtime

            if self._manager is None and self._default_factory:
                self._manager = tiiny_runtime.WeightManager(0)
            manifest = self.config["weight_manifests"][component]
            relative = self.config["artifacts"][component][str(bucket_key)]
            with tiiny_runtime.WeightPackage(str(self.root / manifest)) as pkg:
                pkg.install(self._manager, pkg.hashes)
            started = time.perf_counter()
            self._sessions[component] = self._factory(self.root / relative, self._manager)
            self.load_seconds[component] = time.perf_counter() - started
        return self._sessions[component]

    def _run_schema8_persistent(self, component, bucket_key, **inputs):
        session = self._load_schema8_persistent(component, bucket_key)
        started = time.perf_counter()
        result = session.run_named(inputs)
        elapsed = time.perf_counter() - started
        current = self.timings.setdefault(component, {"calls": 0, "wall_seconds": 0.0, "kernel_seconds": 0.0})
        current["calls"] += 1
        current["wall_seconds"] += elapsed
        current["kernel_seconds"] += session.kernel_seconds
        return result

    def _generate_schema8(
        self,
        prompt="",
        *,
        seed=42,
        width=None,
        height=None,
        initial_latents=None,
    ):
        profile = resolve_profile(self.config, width, height)
        checked = check_package(self.root, profile.width, profile.height)
        if not checked["ready"]:
            raise FileNotFoundError("Selected profile is missing model assets:\n" + "\n".join(checked["missing"]))
        self.close()
        self.timings, self.load_seconds = {}, {}
        started = time.perf_counter()

        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.root / self.config["tokenizer"], local_files_only=True)
            self.text_config = json.loads((self.root / self.config["text_config"]).read_text())
        te_cfg = self.config["text_encoder"]
        ids = self.tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"][: te_cfg["prompt_tokens"]]
        if not ids:
            raise ValueError("Prompt tokenized to zero tokens")
        cond_tokens = len(ids)
        emb_rows = self._lookup_embedding_rows(ids)

        text_cap = next(c for c in sorted(te_cfg["sequence_lengths"]) if c >= cond_tokens)
        te_inputs = text_mrope_inputs(ids, emb_rows, self.text_config, text_cap)
        kv_shape = (1, te_cfg["num_key_value_heads"], text_cap, te_cfg["head_dim"])
        kv_dtype = torch.int8 if te_cfg.get("cache_precision", "float16") == "hmfp8" else torch.float16
        key_cache = torch.zeros(kv_shape, dtype=kv_dtype)
        value_cache = torch.zeros(kv_shape, dtype=kv_dtype)
        te_parts = te_cfg["parts"]
        for idx, part in enumerate(te_parts):
            comp = part["component"]
            is_last = idx == len(te_parts) - 1
            call_inputs = {
                "inputs_embeds": te_inputs["inputs_embeds"],
                "rope_cos": te_inputs["rope_cos"],
                "rope_sin": te_inputs["rope_sin"],
                "active_tokens": te_inputs["active_tokens"],
                "key_cache": key_cache,
                "value_cache": value_cache,
            }
            if idx == 0:
                call_inputs["deepstack_0"] = te_inputs["deepstack_0"]
                call_inputs["deepstack_1"] = te_inputs["deepstack_1"]
                call_inputs["deepstack_2"] = te_inputs["deepstack_2"]
            if is_last:
                call_inputs["conditioning_mask"] = te_inputs["conditioning_mask"]
            out_name = "text_features" if is_last else "hidden_states_out"
            raw_out = self._run_schema8_isolated(comp, text_cap, **call_inputs)[out_name]
            valid_out = raw_out[:, :cond_tokens].clone()
            if not torch.isfinite(valid_out).all():
                raise FloatingPointError(f"{comp} returned nonfinite prefix features")
            if is_last:
                cond_embeds = valid_out
            else:
                te_inputs["inputs_embeds"].zero_()
                te_inputs["inputs_embeds"][:, :cond_tokens] = valid_out
        del te_inputs, key_cache, value_cache

        if initial_latents is None:
            with torch.inference_mode():
                noise = torch.randn(
                    profile.latent_shape,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    dtype=torch.float32,
                )
        else:
            noise = torch.as_tensor(initial_latents, dtype=torch.float32).clone()
            if noise.shape != profile.latent_shape or not torch.isfinite(noise).all():
                raise ValueError(f"Initial normalized latents must be finite {profile.latent_shape}")
        latents = patchify_latents(noise)

        dit_cfg = self.config["dit"]
        target_tokens = profile.image_tokens
        active_dit = cond_tokens + target_tokens
        dit_cap = next(c for c in sorted(dit_cfg["token_lengths"]) if c >= active_dit)
        cos, sin = dit_rope_schema8(
            cond_tokens,
            profile.width,
            profile.height,
            dit_cap,
            dit_cfg["head_dim"],
            dit_cfg["rope_freq_dim"],
            dit_cfg["rope_theta"],
        )
        adaln_selector = build_adaln_selector(cond_tokens, target_tokens, dit_cap)
        dit_mask = torch.zeros((1, 1, 1, dit_cap), dtype=torch.float16)
        dit_mask[..., :active_dit] = 1.0
        active_arr = torch.tensor([active_dit], dtype=torch.int32)
        proj_tile = self.config["execution"]["projection_tile"]
        sigmas = torch.tensor(self.config["sampling"]["sigmas"], dtype=torch.float32)
        dit_parts = dit_cfg["parts"]
        hidden_buf = torch.zeros((1, dit_cap, dit_cfg["hidden_size"]), dtype=torch.float16)

        for step in range(dit_cfg["pdd_heads"]):
            proj_chunks = []
            for start in range(0, target_tokens, proj_tile):
                window = latents[:, start : start + proj_tile].half()
                padded_w = torch.zeros((1, proj_tile, window.shape[-1]), dtype=torch.float16)
                padded_w[:, : window.shape[1]] = window
                emb = self._run_schema8_persistent("image_projection", proj_tile, image_tokens=padded_w)[
                    "image_embeds"
                ][:, : window.shape[1]]
                if not torch.isfinite(emb).all():
                    raise FloatingPointError("image_projection returned nonfinite values")
                proj_chunks.append(emb)
            img_embeds = torch.cat(proj_chunks, dim=1)

            hidden_buf.zero_()
            hidden_buf[:, :cond_tokens] = cond_embeds
            hidden_buf[:, cond_tokens:active_dit] = img_embeds
            ts_feat = timestep_features(sigmas[step])
            ts_embed = None
            for idx, part in enumerate(dit_parts):
                comp = part["component"]
                is_last = idx == len(dit_parts) - 1
                part_in = {
                    "hidden_states": hidden_buf,
                    "adaln_selector": adaln_selector,
                    "rope_cos": cos,
                    "rope_sin": sin,
                    "attention_mask": dit_mask,
                    "active_tokens": active_arr,
                }
                if idx == 0:
                    part_in["timestep_features"] = ts_feat
                else:
                    part_in["timestep_embedding"] = ts_embed
                res = self._run_schema8_isolated(comp, dit_cap, **part_in)
                if idx == 0:
                    ts_embed = res["timestep_embedding"].half()
                    if not torch.isfinite(ts_embed).all():
                        raise FloatingPointError("Nonfinite timestep_embedding")
                if not is_last:
                    prefix_h = res["hidden_states_out"][:, :active_dit].clone()
                    if not torch.isfinite(prefix_h).all():
                        raise FloatingPointError(f"{comp} returned nonfinite hidden_states_out")
                    hidden_buf.zero_()
                    hidden_buf[:, :active_dit] = prefix_h
                else:
                    vel = res["image_velocities"][:, cond_tokens:active_dit, step].float()
                    if not torch.isfinite(vel).all():
                        raise FloatingPointError(f"Nonfinite DiT velocity at PDD step {step}")
                    latents += (sigmas[step] - sigmas[step + 1]) * vel
                    if not torch.isfinite(latents).all():
                        raise FloatingPointError(f"Nonfinite latent after PDD step {step}")
            logger.info("PDD step %d/%d", step + 1, dit_cfg["pdd_heads"])

        self.close()
        normalized = unpatchify_latents(latents, profile)
        raw = denormalize_latents(normalized, self.config["vae"])
        ys, yo = vae_window_axis(profile.height)
        xs, xo = vae_window_axis(profile.width)
        vae_tile = self.config["vae"]["window_size"]
        tiles = []
        try:
            for y in ys:
                row = []
                for x in xs:
                    value = self._run_schema8_persistent(
                        "vae_decode",
                        vae_tile,
                        hidden_states=raw[:, :, y // 16 : y // 16 + 16, x // 16 : x // 16 + 16].half(),
                    )["sample"]
                    if value.shape != (1, 3, 256, 256) or not torch.isfinite(value).all():
                        raise FloatingPointError("Shared VAE tile must return finite [1,3,256,256]")
                    row.append(value.float())
                tiles.append(row)
        finally:
            self.close()
        sample = stitch_vae_tiles(tiles, yo, xo)
        if sample.shape != (1, 3, profile.height, profile.width):
            raise ValueError("Decoded VAE windows must assemble to the requested image dimensions")
        image = pixels_to_image(sample, self.config["vae"])
        elapsed = time.perf_counter() - started
        self.last_result = {
            "width": profile.width,
            "height": profile.height,
            "seed": seed,
            "steps": dit_cfg["pdd_heads"],
            "valid_text_tokens": cond_tokens,
            "image_tokens": target_tokens,
            "image_token_capacity": dit_cap,
            "elapsed_seconds": elapsed,
            "model_load_seconds": self.load_seconds,
            "components": self.timings,
            "execution_scope": checked["execution_scope"],
            "vae_layout": self.config["vae"]["layout"],
        }
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, elapsed)
        return image, normalized

    def close(self):
        for session in self._sessions.values():
            close = getattr(session, "close", None)
            if close is not None:
                close()
        self._sessions.clear()
        if self._owns_manager and self._manager is not None:
            self._manager.close()
            self._manager = None
        self._active_resolution = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
