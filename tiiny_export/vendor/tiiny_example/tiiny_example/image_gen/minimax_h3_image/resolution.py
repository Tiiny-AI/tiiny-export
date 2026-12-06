"""Exact MiniMax image presets and shared DiT/image-projection capacities."""

from dataclasses import dataclass


RESOLUTION_PRESETS = {
    "720": {
        "1:1": (736, 736),
        "4:3": (832, 640),
        "3:4": (640, 832),
        "16:9": (960, 544),
        "9:16": (544, 960),
    },
    "1k": {
        "1:1": (1024, 1024),
        "4:3": (1184, 896),
        "3:4": (896, 1184),
        "16:9": (1376, 768),
        "9:16": (768, 1376),
    },
    "1.5k": {
        "1:1": (1536, 1536),
        "4:3": (1792, 1344),
        "3:4": (1344, 1792),
        "16:9": (2048, 1152),
        "9:16": (1152, 2048),
    },
}


@dataclass(frozen=True)
class ResolutionProfile:
    width: int
    height: int
    image_token_capacity: int
    text_sequence_length: int = 256

    @property
    def image_tokens(self):
        return (self.width // 32) * (self.height // 32)

    @property
    def sequence_length(self):
        return self.text_sequence_length + self.image_token_capacity

    @property
    def latent_shape(self):
        return (1, 24, self.height // 16, self.width // 16)


def resolve_preset_size(resolution="1k", aspect_ratio="1:1"):
    try:
        return RESOLUTION_PRESETS[resolution.lower()][aspect_ratio]
    except KeyError as error:
        raise ValueError(f"Unsupported resolution/aspect ratio: {resolution}, {aspect_ratio}") from error


def resolve_profile(config, width=None, height=None):
    if (width is None) != (height is None):
        raise ValueError("Provide width and height together")
    if width is None:
        width, height = config.get("width", 1024), config.get("height", 1024)
    if any(type(side) is not int or side <= 0 or side % 32 for side in (width, height)):
        raise ValueError("Width and height must be positive integer multiples of 32")
    key = f"{width}:{height}"
    if key not in config["image_sizes"]:
        raise ValueError(f"No exported profile for {width}x{height}")
    count = (width // 32) * (height // 32)
    if config.get("schema_version") == 8:
        dit_caps = sorted(config["dit"]["token_lengths"])
        capacity = next((value for value in dit_caps if value >= count), None)
        if capacity is None:
            raise ValueError(f"No DiT capacity fits {count} image tokens")
        text_cap = sorted(config["text_encoder"]["sequence_lengths"])[0]
        return ResolutionProfile(width, height, capacity, text_cap)
    vae_key = "256" if config["vae"].get("layout") == "tiled_host" else key
    if vae_key not in config["artifacts"]["vae"]:
        raise ValueError(f"No exported VAE profile for {width}x{height}")
    artifacts = config["artifacts"]
    common = set(map(int, artifacts["image_projection"])) & set(map(int, artifacts["denoiser"]))
    capacity = next((value for value in sorted(common) if value >= count), None)
    if capacity is None:
        raise ValueError(f"No common image-projection/DiT capacity fits {count} image tokens")
    return ResolutionProfile(width, height, capacity, config["text_encoder"]["sequence_length"])
