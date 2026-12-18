"""Craft export pipeline for Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Sequence

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.component_spec import CraftBundle
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    GraphEntry,
)

from .graph import build_parakeet_tdt_graph
from .specs import ALL_PARAKEET_COMPONENTS, quantization_options
from .weights import ParakeetTDTWeightResolver, ensure_safetensors_from_nemo


DEFAULT_MEL_WIDTHS: tuple[int, ...] = (1001, 3001, 6001)


class ParakeetTDTCraftPipeline(CraftExportPipeline):
    supports_replacement_kit = False

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "parakeet_tdt_06b_v3",
        components: Sequence[str] | None = None,
        mel_widths: Sequence[int] = DEFAULT_MEL_WIDTHS,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups: dict | None = None,
        bits: int | None = None,
        safetensors_cache_dir: str | Path | None = None,
    ) -> None:
        self._src_dir = Path(model_dir)
        self.components = ALL_PARAKEET_COMPONENTS if components is None else tuple(components)
        self._mel_widths = tuple(int(w) for w in mel_widths)
        self.weight_bits = weight_bits if weight_bits is not None else bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self._quant_opts = quantization_options(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        self._sf_cache_dir = str(safetensors_cache_dir) if safetensors_cache_dir else "/tmp/parakeet_tdt_sf_cache"
        super().__init__(model_dir=self._src_dir, model_name=model_name)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "mel_widths": list(self._mel_widths),
            "weight_bits": self.weight_bits,
            "act_bits": self.act_bits,
            "quant_groups": self.quant_groups,
            "safetensors_cache_dir": self._sf_cache_dir,
        }

    @cached_property
    def _sf_dir(self) -> Path:
        nemo_files = sorted(self._src_dir.glob("*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo checkpoint found in {self._src_dir}")
        sf_path = ensure_safetensors_from_nemo(nemo_files[0], Path(self._sf_cache_dir) / "model.safetensors")
        return sf_path.parent

    def _build_encoder(self, width: int) -> CraftGraphSpec:
        q = self._quant_opts["encoder"]
        return build_parakeet_tdt_graph(
            model_name=self.model_name,
            component="encoder",
            mel_width=width,
            bits=q["bits"],
            act_bits=q["act_bits"],
        )

    def _build_decoder_joint(self) -> CraftGraphSpec:
        q = self._quant_opts["decoder_joint"]
        return build_parakeet_tdt_graph(
            model_name=self.model_name,
            component="decoder_joint",
            bits=q["bits"],
            act_bits=q["act_bits"],
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        if "encoder" in self.components:
            for width in self._mel_widths:
                entries.append(
                    GraphEntry(
                        name=f"{self.model_name}_encoder_{width}",
                        build=lambda w=width: self._build_encoder(w),
                    )
                )
        if "decoder_joint" in self.components:
            entries.append(
                GraphEntry(
                    name=f"{self.model_name}_decoder_joint",
                    build=self._build_decoder_joint,
                )
            )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return ParakeetTDTWeightResolver(
            self._sf_dir,
            registry,
            default_file="model.safetensors",
            cache_dir=params_cache_dir,
        )


def export_craft_bundle(
    *,
    model_dir: str | Path,
    model_name: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    components: Sequence[str] | None = None,
    mel_widths: Sequence[int] = DEFAULT_MEL_WIDTHS,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    bits: int | None = None,
    safetensors_cache_dir: str | Path | None = None,
    debug_dir: str | Path | None = None,
    max_concurrent: int | None = None,
) -> CraftBundle:
    pipeline = ParakeetTDTCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        components=components,
        mel_widths=mel_widths,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
        bits=bits,
        safetensors_cache_dir=safetensors_cache_dir or (Path(cache_dir) / "safetensors"),
    )
    return pipeline.export_bundle(
        output_dir=output_dir,
        cache_dir=cache_dir,
        debug_dir=debug_dir,
        max_concurrent=max_concurrent,
    )
