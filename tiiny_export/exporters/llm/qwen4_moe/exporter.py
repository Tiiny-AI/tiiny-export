"""Component-pipeline exporter for Qwen4-MoE (Qwen4-35B-A3B)."""

from __future__ import annotations

from typing import Callable

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.qwen4_moe.assets import validate_tokenizer_files, write_generation_config
from tiiny_export.exporters.llm.qwen4_moe.config_builder import Qwen4MoeConfigBuilder
from tiiny_export.exporters.llm.qwen4_moe.ple_assets import export_ple_tables
from tiiny_export.exporters.llm.qwen4_moe.specs import MODELS, get_vision_metadata


class Qwen4MoeExporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"
    model_configs = MODELS

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
    ) -> None:
        self._ple_assets: dict[str, str] = {}
        super().__init__(
            model_type,
            config=self.model_configs[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _has_vision(self) -> bool:
        return get_vision_metadata(self.model_dir) is not None

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config, include_vision=self._has_vision())

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            vision_export_fn=self._export_craft_vision_component if self._has_vision() else None,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _export_craft_vision_component(self, **params):
        from .craft.export import export_vision_craft_bundle

        return export_vision_craft_bundle(**params)

    def _copy_tokenizer(self) -> None:
        from pathlib import Path
        import shutil

        model_path = Path(self.model_dir)
        compat_dir = model_path / "tokenizer-compat"
        tok_src = compat_dir if compat_dir.is_dir() else model_path
        validate_tokenizer_files(str(tok_src))
        out_path = Path(self.hmm_target_dir) / self.model_name
        out_path.mkdir(parents=True, exist_ok=True)
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "special_tokens_map.json",
        ):
            src = tok_src / fname
            if src.is_file():
                shutil.copy2(src, out_path / fname)
        for fname in (
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        ):
            src = model_path / fname
            if src.is_file():
                shutil.copy2(src, out_path / fname)

    def _write_generation_config(self) -> None:
        from pathlib import Path
        import shutil

        src_gen = Path(self.model_dir) / "generation_config.json"
        if src_gen.is_file():
            dst_dir = Path(self.hmm_target_dir) / self.model_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_gen, dst_dir / "generation_config.json")
            return
        write_generation_config(
            output_dir=self.hmm_target_dir,
            model_name=self.model_name,
            transformers_version=self.config.generation_transformers_version,
        )

    def _export_ple_tables(self) -> None:
        self._ple_assets = export_ple_tables(
            model_dir=self.model_dir,
            output_dir=self.hmm_target_dir,
            group_size=self.config.ple_quant_group_size,
        )

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        if not self._ple_assets:
            self._export_ple_tables()
        return Qwen4MoeConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(
            artifact_registry=registry,
            text_config=super()._build_config(registry),
            ple_assets=self._ple_assets,
        )

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer, self._write_generation_config]


def create_exporter(model_type: str, **kwargs) -> Qwen4MoeExporter:
    return Qwen4MoeExporter(model_type, **kwargs)
