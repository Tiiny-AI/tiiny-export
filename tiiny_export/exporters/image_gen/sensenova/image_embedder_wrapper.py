from typing import cast

import torch

from tiiny_export.exporters.image_gen.sensenova.native.models.neo_unify.modeling_neo_vit import (
    NEOVisionModel,
    apply_2d_rotary_pos_emb,
)


class NEOVisionModelWrapper(NEOVisionModel):
    def __init__(self, config):
        super().__init__(config)

    @classmethod
    def from_vision(cls, vision_model: NEOVisionModel) -> "NEOVisionModelWrapper":
        if isinstance(vision_model, cls):
            return vision_model
        if not isinstance(vision_model, NEOVisionModel):
            raise TypeError(f"Expected NEOVisionModel, got {type(vision_model)!r}.")
        vision_model.__class__ = cls
        vision_model.embeddings._ensure_rope_cache(torch.device("cpu"))
        return cast("NEOVisionModelWrapper", vision_model)

    def forward(self, pixel_values: torch.Tensor, abs_pos_x: torch.Tensor, abs_pos_y: torch.Tensor) -> torch.Tensor:
        patch_embeds_2d = self.embeddings.gelu(self.embeddings.patch_embedding(pixel_values))
        grid_h = patch_embeds_2d.shape[2]
        grid_w = patch_embeds_2d.shape[3]
        patch_embeds = patch_embeds_2d.permute(0, 2, 3, 1).reshape(-1, self.embeddings.embed_dim)
        patch_embeds = apply_2d_rotary_pos_emb(
            patch_embeds.to(torch.float32),  # RoPE calculations are often more stable in float32
            self.embeddings.cos_cached_x,
            self.embeddings.sin_cached_x,
            self.embeddings.cos_cached_y,
            self.embeddings.sin_cached_y,
            abs_pos_x,
            abs_pos_y,
        ).to(self.embeddings.patch_embedding.weight.dtype)
        patch_embeds = patch_embeds.view(1, grid_h, grid_w, self.embeddings.embed_dim).permute(0, 3, 1, 2)
        image_embeds = self.embeddings.dense_embedding(patch_embeds).permute(0, 2, 3, 1)
        return image_embeds.reshape(1, -1, self.embeddings.llm_embed_dim)
