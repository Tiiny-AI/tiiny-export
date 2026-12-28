"""One 32 x 32 window covers the entire 448px image, including local ViT layers."""

import json

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    GroupMatMul,
    Softmax,
    Tensor,
    TensorTransform,
    add,
    gelu,
    mul,
    nn,
    reshape,
    transpose,
)

from .weights import VisionRotary


def vision_theta(model_dir, image_size: int, expected_num_layers: int) -> float:
    raw = json.loads((model_dir / "config.json").read_text())
    cfg = raw["vision_config"]
    expected = {
        "model_type": "muse_glimmer_vision",
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "num_attention_heads": 16,
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
        "num_hidden_layers": expected_num_layers,
        "use_ij_pos_encoding": True,
    }
    if image_size != 448 or raw.get("model_type") != "muse_glimmer" or "quantization_config" in raw:
        raise ValueError("Expected Muse Glimmer BF16 with one 448px image")
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Unsupported Muse vision {key}, expected {value}")
    if (
        len(cfg["layer_types"]) != expected_num_layers
        or set(cfg["layer_types"]) - {"window_attention", "full_attention"}
        or cfg["rope_parameters"]["rope_type"] not in {"default", "axial"}
        or cfg["rope_parameters"]["rope_theta"] != 10000
    ):
        raise ValueError("Unsupported Muse vision attention")
    if (
        raw["projector_hidden_act"] != "gelu"
        or raw["projector_hidden_size"] != 4096
        or raw["out_hidden_size"] != 6144
        or raw["text_config"]["hidden_size"] != 6656
    ):
        raise ValueError("Unsupported Muse image projector")
    return float(cfg["rope_parameters"]["rope_theta"])


class VisionEntry(nn.Model):
    def __init__(self):
        self.projection = nn.Linear(1216, 1536, bias=False, bits=8)
        self.positions = nn.Parameter((1024, 1536))
        self.ln_pre = nn.LayerNorm(1536, eps=1e-5)
        self.set_checkpoint_bindings(
            {
                "projection.weight": CheckpointBinding(
                    "patch_embedder.patch_embedding.weight", (TensorTransform.pad(axis=1, after=40),)
                ),
                "positions": CheckpointBinding("patch_embedder.position_embedding_table.weight"),
            }
        )

    def forward(self, pixel_values: Tensor) -> Tensor:
        # At native resolution the reference interpolation indexes the table directly.
        return self.ln_pre(add(self.projection(pixel_values), reshape(self.positions.value(), (1, 1024, 1536))))


def attention_bindings():
    """Expand 16 heads from 96 to 128, and insert matching zeros in the output projection."""
    bindings = {}
    for name in ("q_proj", "k_proj", "v_proj"):
        for suffix, tail in (("bias", ()), ("weight", (1536,))):
            key = f"attn.{name}.{suffix}"
            bindings[key] = CheckpointBinding(
                key,
                (
                    TensorTransform("reshape", (16, 2, 48, *tail)),
                    TensorTransform.pad(axis=2, after=16),
                    TensorTransform("reshape", (2048, *tail)),
                ),
            )
    bindings["attn.proj.weight"] = CheckpointBinding(
        "attn.proj.weight",
        (
            TensorTransform("reshape", (1536, 16, 2, 48)),
            TensorTransform.pad(axis=3, after=16),
            TensorTransform("reshape", (1536, 2048)),
        ),
    )
    return bindings


class VisionAttention(nn.Module):
    def __init__(self, theta):
        self.q_proj = nn.Linear(1536, 2048, bias=True, bits=8)
        self.k_proj = nn.Linear(1536, 2048, bias=True, bits=8)
        self.v_proj = nn.Linear(1536, 2048, bias=True, bits=8)
        self.proj = nn.Linear(2048, 1536, bias=True, bits=8)
        self.rope = nn.RoPE()
        self.cos = DerivedConstant("muse.vision.cos", (1024, 128), "float16", VisionRotary(theta, "cos"))
        self.sin = DerivedConstant("muse.vision.sin", (1024, 128), "float16", VisionRotary(theta, "sin"))
        self.qk = GroupMatMul(1)
        self.pv = GroupMatMul(1)
        self.softmax = Softmax(dim=-1)

    def _heads(self, x):
        return transpose(reshape(x, (1, 1024, 16, 128)), (0, 2, 1, 3))

    def forward(self, x: Tensor) -> Tensor:
        cos = reshape(self.cos.value(), (1, 1, 1024, 128))
        sin = reshape(self.sin.value(), (1, 1, 1024, 128))
        q = self.rope(self._heads(self.q_proj(x)), cos, sin)
        k = self.rope(self._heads(self.k_proj(x)), cos, sin)
        v = self._heads(self.v_proj(x))
        scores = mul(self.qk(q, transpose(k, (0, 1, 3, 2))), 96**-0.5)
        result = self.pv(self.softmax(scores), v)
        return self.proj(reshape(transpose(result, (0, 2, 1, 3)), (1, 1024, 2048)))


class VisionMLP(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(1536, 8960, bias=True, bits=8)
        self.fc2 = nn.Linear(8960, 1536, bias=True, bits=8)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(gelu(self.fc1(x), approximate=False))


class VisionLayer(nn.Model):
    def __init__(self, theta):
        self.norm1 = nn.LayerNorm(1536, eps=1e-5)
        self.norm2 = nn.LayerNorm(1536, eps=1e-5)
        self.attn = VisionAttention(theta)
        self.mlp = VisionMLP()
        self.set_checkpoint_bindings(attention_bindings())

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden)))
        return add(hidden, self.mlp(self.norm2(hidden)))


class VisionExit(nn.Model):
    def __init__(self):
        self.ln_post = nn.LayerNorm(1536, eps=1e-5)
        self.fc1 = nn.Linear(6144, 4096, bias=False, bits=8)
        self.fc2 = nn.Linear(4096, 4096, bias=False, bits=8)
        self.vision_projection = nn.Linear(4096, 6656, bias=False, bits=8)
        self.set_checkpoint_bindings(
            {
                "ln_post.weight": CheckpointBinding("vision_tower.ln_post.weight"),
                "ln_post.bias": CheckpointBinding("vision_tower.ln_post.bias"),
                "fc1.weight": CheckpointBinding("vision_adapter.fc1.weight"),
                "fc2.weight": CheckpointBinding("vision_adapter.fc2.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        # Interleave the four subpixels for each channel, then flatten channels.
        blocks = transpose(reshape(self.ln_post(hidden), (16, 2, 16, 3072)), (0, 2, 1, 3))
        pixels = transpose(reshape(blocks, (1, 256, 4, 1536)), (0, 1, 3, 2))
        x = gelu(self.fc1(reshape(pixels, (1, 256, 6144))), approximate=False)
        return self.vision_projection(gelu(self.fc2(x), approximate=False))
