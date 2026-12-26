"""Add the image session and sliding mask settings to the standard text package."""

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import MuseConfig


def add_vision_config(config: dict, cfg: MuseConfig, registry: ArtifactRegistry, relative_path) -> None:
    vision_key = cfg.vision_patch_capacity if cfg.vision_patch_capacity is not None else cfg.image_size
    path = registry.get_hmm("vision_encoder", vision_key)
    ports = registry.get_craft_port("vision_encoder", vision_key)
    if not path or not ports or registry.get_craft_component("vision_encoder") is None:
        raise RuntimeError("Missing native Muse Glimmer vision encoder or port metadata")
    config.update(
        sliding_window=cfg.sliding_window,
        vision_path=relative_path(path),
        vision_ports_path=relative_path(ports),
        image_size=cfg.image_size,
    )
    if cfg.vision_patch_capacity is not None:
        config.update(
            patch_capacity=cfg.vision_patch_capacity,
            max_image_tokens=cfg.vision_patch_capacity // 4,
        )


def add_draft_config(config: dict, registry: ArtifactRegistry, relative_path) -> None:
    from .specs import DRAFT_BUCKETS

    graphs = {}
    manifests = registry.get_weight_manifests(("llm", *DRAFT_BUCKETS, "assistant"))
    for name, widths in {**DRAFT_BUCKETS, "assistant": (16,)}.items():
        if name != "assistant" and manifests[name] != manifests["llm"]:
            raise RuntimeError(f"{name} must share the target weight package")
        graphs[name] = {}
        for width in widths:
            path = registry.get_hmm(name, width)
            ports = registry.get_craft_port(name, width)
            if not path or not ports:
                raise RuntimeError(f"Missing DFlash-2 graph or port metadata for {name}[{width}]")
            graphs[name][str(width)] = {"path": relative_path(path), "ports": relative_path(ports)}

    draft = {"graphs": graphs}
    for key, component, filename in (
        ("tokens", "shortlist", "draft_tokens.safetensors"),
        ("codebooks", "assistant", "draft_codebooks.safetensors"),
    ):
        path = registry.get_craft_component(component)["assets"].get(filename)
        if not path:
            raise RuntimeError(f"Missing DFlash-2 asset {filename}")
        draft[key] = relative_path(path)
    config["dflash2"] = draft
    config["weight_manifests"]["assistant"] = relative_path(manifests["assistant"])
