"""Component-pipeline exporter for Ministral 3."""

from __future__ import annotations

import json
import os

from tiiny_export.exporters.common.component_spec import ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.ministral3.specs import MODELS


class Ministral3Exporter(BaseTextLLMExporter):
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
        super().__init__(
            model_type,
            config=MODELS[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config, export_fn=self._export_craft_component, int8=self.int8, quant_groups=self.quant_groups
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _copy_tokenizer(self) -> None:
        super()._copy_tokenizer()
        tokenizer_config_path = os.path.join(self.hmm_target_dir, self.model_name, "tokenizer_config.json")
        if not os.path.isfile(tokenizer_config_path):
            return
        with open(tokenizer_config_path, "r", encoding="utf-8") as config_file:
            tokenizer_config = json.load(config_file)
        tokenizer_config["fix_mistral_regex"] = True
        with open(tokenizer_config_path, "w", encoding="utf-8") as config_file:
            json.dump(tokenizer_config, config_file, indent=2, ensure_ascii=False)


def create_exporter(model_type: str, **kwargs) -> Ministral3Exporter:
    return Ministral3Exporter(model_type, **kwargs)
