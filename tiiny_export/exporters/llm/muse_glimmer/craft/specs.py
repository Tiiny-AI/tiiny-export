"""Group by checkpoint so the target and all its verifiers share one weight package."""

import hashlib
from pathlib import Path

from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup

from ..specs import DRAFT_BUCKETS, MuseConfig


def build_component_specs(cfg: MuseConfig) -> list[ComponentSpec]:
    vision_bucket = cfg.vision_patch_capacity if cfg.vision_patch_capacity is not None else cfg.image_size
    buckets = {"vision_encoder": (vision_bucket,), "llm": cfg.input_sequence_lengths}
    if cfg.dflash2:
        buckets.update(DRAFT_BUCKETS, assistant=(16,))
    return [
        ComponentSpec(name=name, kind="craft", export_fn=None, buckets=tuple(BucketSpec(key=n) for n in widths))
        for name, widths in buckets.items()
    ]


def build_groups(cfg: MuseConfig, *, vision_fn, text_fn, assistant_fn, int8, quant_groups) -> list[CraftBuildGroup]:
    vision_params = {"image_size": cfg.image_size, "expected_num_layers": cfg.vision_layers}
    if cfg.vision_patch_capacity is not None:
        vision_params["patch_capacity"] = cfg.vision_patch_capacity
    groups = [
        CraftBuildGroup(
            name="vision_encoder",
            components=("vision_encoder",),
            export_fn=vision_fn,
            params=vision_params,
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="llm",
            components=("llm", *DRAFT_BUCKETS) if cfg.dflash2 else ("llm",),
            export_fn=text_fn,
            params={
                "context_length": cfg.context_length,
                "draft": bool(cfg.dflash2),
                "input_sequence_lengths": cfg.input_sequence_lengths,
                "expected_num_layers": cfg.llm_layers,
                "sliding_window": cfg.sliding_window,
                "cache_hmfp": True,
                "int8": int8,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json", "tokenizer.json") if cfg.dflash2 else ("config.json",),
        ),
    ]
    if cfg.dflash2:
        source = Path(cfg.dflash2)
        weights = (source / "model.safetensors").stat()
        # The assistant lives outside the target checkpoint tree. Include its
        # identity in the same request key used for reuse and packaging.
        groups.append(
            CraftBuildGroup(
                name="assistant",
                components=("assistant",),
                export_fn=assistant_fn,
                params={
                    "model_dir": str(source),
                    "source_stamp": (
                        hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
                        weights.st_size,
                        weights.st_mtime_ns,
                    ),
                },
                checkpoint_configs=(),
            )
        )
    return groups
