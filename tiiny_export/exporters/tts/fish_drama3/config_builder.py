"""Runtime package for Fish Audio Drama 3."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import (
    CODEBOOK_EMBEDDING,
    CODEC_CHUNK_SIZE,
    CODEC_ENCODER_CHUNK_SIZE,
    CODEC_ENCODER_MAX_POSITIONS,
    CODEC_HOP_LENGTH,
    CODEC_MAX_POSITIONS,
    CODEC_WINDOW,
    DAC_ENCODER_WINDOW,
    INPUT_SEQUENCE_LENGTHS,
    MTP_COMPONENTS,
    NUM_CODEBOOKS,
    RESIDUAL_CODEBOOK_SIZE,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
    TOKEN_EMBEDDING,
    TOKENIZER,
    FishDrama3Config,
)


class FishDrama3ConfigBuilder:
    def __init__(self, *, cfg: FishDrama3Config, model_dir: str, output_dir: str) -> None:
        self.cfg = cfg
        self.model_dir = model_dir
        self.output_dir = output_dir

    def _relative_path(self, path: str) -> str:
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        manifests = artifact_registry.get_weight_manifests(tuple(self.cfg.buckets))
        if not manifests:
            raise RuntimeError("Missing required Craft weight manifests for Drama 3")

        def asset(component: str, name: str) -> str:
            metadata = artifact_registry.get_craft_component(component)
            if not metadata or name not in metadata["assets"]:
                raise RuntimeError(f"Missing required lookup table {name}")
            return self._relative_path(metadata["assets"][name])

        def graph_paths(component: str, length: int) -> tuple[str, str]:
            hmm = artifact_registry.get_hmm(component, length)
            ports = artifact_registry.get_craft_port(component, length)
            if not hmm or not ports:
                raise RuntimeError(f"Missing required Craft artifacts for {component}[{length}]")
            return self._relative_path(hmm), self._relative_path(ports)

        pairs = {}
        prefill, decode = INPUT_SEQUENCE_LENGTHS
        for component in ("llm", *MTP_COMPONENTS):
            path, ports = graph_paths(component, prefill)
            decode_path, decode_ports = graph_paths(component, decode)
            pairs[component] = dict(
                prefill_path=path, prefill_ports_path=ports, decode_path=decode_path, decode_ports_path=decode_ports
            )
        encoder, encoder_ports = graph_paths("codec_encoder", CODEC_ENCODER_CHUNK_SIZE)
        decoder, decoder_ports = graph_paths("codec_decoder", CODEC_CHUNK_SIZE)
        source = json.loads((Path(self.model_dir) / "config.json").read_text(encoding="utf-8"))
        audio = source["audio_decoder_config"]
        if (audio["num_codebooks"], audio["vocab_size"]) != (NUM_CODEBOOKS, SEMANTIC_CODEBOOK_SIZE):
            raise ValueError("Drama 3 requires ten codebooks with 4096 entries")
        return dict(
            weight_manifests={name: self._relative_path(path) for name, path in manifests.items()},
            attention_pairs=pairs,
            context_length=self.cfg.context_length,
            tokenizer_path=TOKENIZER,
            embedding_path=asset("llm", TOKEN_EMBEDDING),
            codebook_embedding_path=asset("mtp_1", CODEBOOK_EMBEDDING),
            semantic_start_token_id=source["semantic_start_token_id"],
            semantic_end_token_id=source["semantic_end_token_id"],
            eos_token_id=source["eos_token_id"],
            codec_encoder_path=encoder,
            codec_encoder_ports_path=encoder_ports,
            codec_decoder_path=decoder,
            codec_decoder_ports_path=decoder_ports,
            encoder_chunk_size=CODEC_ENCODER_CHUNK_SIZE,
            encoder_window=DAC_ENCODER_WINDOW,
            encoder_max_positions=CODEC_ENCODER_MAX_POSITIONS,
            codec_chunk_size=CODEC_CHUNK_SIZE,
            codec_window=CODEC_WINDOW,
            codec_max_positions=CODEC_MAX_POSITIONS,
            num_codebooks=NUM_CODEBOOKS,
            residual_codebook_size=RESIDUAL_CODEBOOK_SIZE,
            hop_length=CODEC_HOP_LENGTH,
            sample_rate=SAMPLE_RATE,
        )
