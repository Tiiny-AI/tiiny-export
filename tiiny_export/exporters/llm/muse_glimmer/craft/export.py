"""Native Muse Glimmer text and still image bundles."""

from functools import cached_property, partial

from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
    QuantPrecision,
    TextCraftPipeline,
    default_cpp_v2_build_options,
    default_llm_build_options,
    format_graph_name,
    token_embedding_asset,
)

from ..specs import DRAFT_BUCKETS, TAPS
from .graph import build_decoder, build_repair, build_scores, build_verify, build_vision
from .model import TextConfig
from .weights import MuseWeightResolver, write_embedding


class MuseTextPipeline(TextCraftPipeline):
    def __init__(self, *, draft=False, **kwargs):
        super().__init__(**kwargs)
        self.draft = draft

    def worker_kwargs(self):
        return {**super().worker_kwargs(), "draft": self.draft}

    @cached_property
    def config(self):
        cfg = TextConfig.load(self.model_dir)
        cfg.validate(self.context_length, self.input_sequence_lengths)
        if self.expected_num_layers is not None and len(cfg.layer_types) != self.expected_num_layers:
            raise ValueError("Unexpected number of Muse decoder layers")
        if self.draft:
            if (
                cfg.hidden_size,
                cfg.vocab_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.sliding_window,
            ) != (6656, 202048, 32, 2, 128, 2048) or cfg.layer_types != (
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ) * 13:
                raise ValueError("DFlash-2 requires the 52-layer Muse Glimmer 1.5 30B target")
            if not self.cache_hmfp:
                raise ValueError("DFlash-2 repair requires packed global caches")
        return cfg

    @cached_property
    def precision(self):
        return QuantPrecision.from_quant(int8=self.int8, quant_groups=self.quant_groups, cache_hmfp=self.cache_hmfp)

    @cached_property
    def shortlist(self):
        from .weights import shortlist_ids

        return shortlist_ids(self.model_dir)

    def graph_entries(self):
        components = {"llm": self.input_sequence_lengths}
        if self.draft:
            components.update(DRAFT_BUCKETS)
        entries = []
        for component, widths in components.items():
            for width in widths:
                name = format_graph_name(self.model_name, component, f"ctx{self.context_length}_s{width}")
                entries.append(GraphEntry(name, partial(self._graph, component, width, name)))
        return entries

    def build_graphs(self):
        return [entry.build() for entry in self.graph_entries()]

    def build_graph_for_length(self, sequence_length):
        return self._graph("llm", sequence_length, self.graph_name(sequence_length))

    def _graph(self, component, width, name):
        args = (self.config, width, self.context_length, self.precision)
        if component in ("llm", "draft_prefill"):
            program, registry = build_decoder(*args, taps=TAPS if component == "draft_prefill" else ())
        elif component == "repair":
            program, registry = build_repair(*args)
        elif component in ("verify", "rolling"):
            program, registry = build_verify(*args, rolling=component == "rolling")
        elif component in ("shortlist", "rank"):
            program, registry = build_scores(
                self.config, width, indices=self.shortlist if component == "shortlist" else None
            )
        else:
            raise ValueError(f"Unknown Muse component {component}")
        return CraftGraphSpec(
            component=component,
            bucket=width,
            name=name,
            weight_group="llm",
            program=program,
            registry=registry,
            compile_options=default_llm_build_options(
                num_layers=len(self.config.layer_types),
                cache_hmfp=self.cache_hmfp,
                opt_level=3 if width == 1 else 2,
                subgraph_level=0,
                loop_layout=None,
            ),
        )

    def create_resolver(self, weight_group, registry, params_cache_dir):
        return MuseWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir, cache_size=4)

    def materialize_bundle(self, *, jobs=None, **kwargs):
        # The head and FFN matrices are large even with a single compiler worker.
        return super().materialize_bundle(jobs=min(2, jobs or 1), **kwargs)

    def materialize_assets(self, weight_group, resolver, bundle_root):
        written = {}
        for name, lookup in self.lookup_assets().items():
            write_embedding(self.model_dir, lookup, bundle_root / name)
            written[name] = name
        assets = {self.component_name: written}
        if self.draft:
            from .weights import write_shortlist

            name = "draft_tokens.safetensors"
            write_shortlist(self.shortlist, bundle_root / name)
            assets["shortlist"] = {name: name}
        return assets

    def lookup_assets(self):
        return token_embedding_asset(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
            source="model.language_model.embed_tokens.weight",
        )


def export_craft_bundle(*, model_dir, model_name, output_dir, cache_dir, sliding_window, debug_dir=None, **kwargs):
    pipeline = MuseTextPipeline(model_dir=model_dir, model_name=model_name, **kwargs)
    if pipeline.config.sliding_window != sliding_window:
        raise ValueError("Muse checkpoint sliding window differs from runtime profile")
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


class MuseVisionPipeline(CraftExportPipeline):
    def __init__(self, *, model_dir, model_name, image_size, expected_num_layers):
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.image_size = image_size
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self):
        return {
            **super().worker_kwargs(),
            "image_size": self.image_size,
            "expected_num_layers": self.expected_num_layers,
        }

    def build_graphs(self):
        from .vision import vision_theta

        theta = vision_theta(self.model_dir, self.image_size, self.expected_num_layers)
        program, registry = build_vision(theta, self.expected_num_layers)
        return [
            CraftGraphSpec(
                component="vision_encoder",
                bucket=self.image_size,
                name=format_graph_name(self.model_name, "vision_encoder", str(self.image_size)),
                weight_group="vision_encoder",
                program=program,
                registry=registry,
                compile_options=default_cpp_v2_build_options(),
            )
        ]

    def lookup_assets(self):
        return {}


def export_vision_craft_bundle(
    *,
    model_dir,
    model_name,
    output_dir,
    cache_dir,
    image_size,
    expected_num_layers,
    patch_capacity=None,
    debug_dir=None,
):
    if patch_capacity is not None:
        from .vision_dynamic import export_muse_vision_bundle

        return export_muse_vision_bundle(
            model_dir=model_dir,
            model_name=model_name,
            output_dir=output_dir,
            cache_dir=cache_dir,
            patch_capacity=patch_capacity,
            window=256,
            bits=8,
            debug_dir=debug_dir,
        )
    pipeline = MuseVisionPipeline(
        model_dir=model_dir, model_name=model_name, image_size=image_size, expected_num_layers=expected_num_layers
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


class MuseAssistantPipeline(CraftExportPipeline):
    def build_graphs(self):
        import tiiny_ir as tir

        from .assistant import WIDTH, validate_assistant
        from .graph import build_assistant

        validate_assistant(self.model_dir)
        program, registry = build_assistant()
        return [
            CraftGraphSpec(
                component="assistant",
                bucket=WIDTH,
                name=format_graph_name(self.model_name, "assistant", str(WIDTH)),
                weight_group="assistant",
                program=program,
                registry=registry,
                compile_options=tir.BuildOptions(ncore=2, opt_level=2, jobs=4),
            )
        ]

    def materialize_assets(self, weight_group, resolver, bundle_root):
        from .weights import write_codebooks

        name = "draft_codebooks.safetensors"
        write_codebooks(self.model_dir, bundle_root / name)
        return {"assistant": {name: name}}


def export_assistant_bundle(*, model_dir, model_name, output_dir, cache_dir, source_stamp, debug_dir=None):
    pipeline = MuseAssistantPipeline(model_dir=model_dir, model_name=model_name)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
