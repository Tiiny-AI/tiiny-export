"""Build the MOSS Image HMM runtime configuration from recorded artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys, relpath_or_same

from .specs import MOSSImageConfig


class MOSSImageConfigBuilder:
    """Build the MOSS Image runtime config from materialized artifacts."""

    def __init__(
        self,
        model_type: str,
        config: MOSSImageConfig,
        registry: ArtifactRegistry,
        output_dir: str | Path,
    ) -> None:
        self.model_type = model_type
        self.config = config
        self.registry = registry
        self.output_dir = output_dir

    def build(self) -> dict[str, Any]:
        components = ("text_encoder", "transformer", "transformer_uncond", "vae")
        root = Path(self.output_dir or ".")
        dyn_cond = dynamic_component_keys(self.registry, "transformer", root)
        dyn_uncond = dynamic_component_keys(self.registry, "transformer_uncond", root)
        if dyn_cond is None or dyn_uncond is None:
            raise RuntimeError(
                "Components 'transformer' and 'transformer_uncond' must expose dynamic 'active_tokens' port"
            )
        if set(dyn_cond) != set(dyn_uncond):
            raise RuntimeError("Mismatched MOSS Image transformer/transformer_uncond buckets; re-export transformer")
        sequence_lengths = sorted(int(key) for key in dyn_cond)
        artifacts = {
            component: {
                str(key): relpath_or_same(path, self.output_dir)
                for key, path in self.registry.get_hmm_map(component).items()
            }
            for component in components
        }
        weight_manifests = {
            component: relpath_or_same(path, self.output_dir)
            for component, path in self.registry.get_weight_manifests(components).items()
        }
        dit_cfg: dict[str, Any] = dict(
            layout="image_text_tokens",
            sequence_lengths=sequence_lengths,
            output_format="velocity_tokens",
            dynamic_tokens=True,
            active_tokens_input="active_tokens",
        )
        model_name = {
            "moss_image_base": "MOSS-Image-Base",
            "moss_image_sft": "MOSS-Image-SFT",
        }.get(self.model_type, "MOSS-Image")
        result = dict(
            schema_version=3,
            model_type=self.model_type,
            model_name=model_name,
            weight_precision=f"int{self.config.weight_bits}",
            # R7 note: io_dtype copies the graph I/O dtype. It is kept unchanged pending the
            # runtime change that would let the loader read it from the HMM graph.
            io_dtype="float16",
            width=self.config.width,
            height=self.config.height,
            text_lengths=list(self.config.text_lengths),
            dim=3072,
            text_dim=4096,
            latent_channels=128,
            head_dim=128,
            rope_base=10000.0,
            tokenizer="tokenizer",
            token_embedding="token_embedding.safetensors",
            text_config="text_config.json",
            artifacts=artifacts,
            weight_manifests=weight_manifests,
            text_encoder=dict(
                input_sequence_length=self.config.text_prefill_length,
                max_sequence_length=self.config.max_text_sequence_length,
                output="text_tokens",
                recurrent_state_init="zeros",
            ),
            sampling=dict(
                steps=50,
                guidance_scale=3.0,
                shift=5.0,
                training_shift=1.0,
                num_train_timesteps=1000,
                uncond_skip_layers=[22],
            ),
            dit=dit_cfg,
            image_sizes=list(self.config.image_sizes),
            vae=dict(
                mode="tiled",
                tile_sizes=list(self.config.vae_tile_sizes),
                group_norm="per_tile",
                tile_overlap_pixels={size: int(size.split(":")[0]) // 4 for size in self.config.vae_tile_sizes},
            ),
            constraints=dict(multiple_of=16, exact_image_size=True),
        )
        if self.config.weight_bits == 4:
            result["component_weight_precision"] = {name: "int4" for name in artifacts}
            result["component_compile_cores"] = {name: 1 if name == "vae" else 2 for name in artifacts}
        return result


def build_config(
    model_type: str,
    config: MOSSImageConfig,
    registry: ArtifactRegistry,
    output_dir: str | Path,
) -> dict[str, Any]:
    return MOSSImageConfigBuilder(model_type, config, registry, output_dir).build()
