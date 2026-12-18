"""Component specs and export topology for parakeet-tdt-0.6b-v3.

Three artifacts, two very different shape strategies:

* ``mel_frontend``  -- CPU ONNX, *one* file, dynamic time axis (dynamo, opset 21).
  Bucketing has no meaning for a frontend that is called before padding.
* ``encoder``       -- HMONNX, one graph per duration bucket.  Static shapes let the
  relative-position table be baked and let every padding mask arrive as an input,
  so the graph holds no mask derivation at all (no arange, compare or reduce).
* ``decoder_joint`` -- HMONNX, single graph.  One TDT step is always
  ``(1 token, 1 frame)``, so it has no shape freedom at all.
"""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.component_spec import (
    AssetSpec,
    ComponentSpec,
)


# Mel frontend constants (mirrors AudioToMelSpectrogramPreprocessor defaults for
# this model).  They live here, not in native/, so the config builder and the
# component export modules stay importable without torch.
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
PREEMPH = 0.97
# features.py: log_zero_guard_type="add", log_zero_guard_value=2**-24
LOG_GUARD_VALUE = 2.0**-24
# features.py CONSTANT, added to the per-feature standard deviation
NORM_EPS = 1e-5

# 16 kHz / hop 160 -> 100 mel frames per second; three stride-2 convs -> 12.5 encoder frames/s
SAMPLES_PER_MEL_FRAME = HOP_LENGTH
MEL_FRAMES_PER_SECOND = 100
SUBSAMPLE_FACTOR = 8
ALIGNMENT = 64

# Names inside the package.  The upstream tokenizer files carry hash prefixes, so
# the staging step rewrites them to these stable names.
EMBEDDING_ASSET = "parakeet_tdt_embedding.safetensors"
TOKENIZER_ASSETS = {
    "spm": "parakeet_tdt_tokenizer.model",
    "vocab": "parakeet_tdt_vocab.txt",
    "spe_vocab": "parakeet_tdt_tokenizer.vocab",
}
RUNTIME_ASSET_DIRNAME = "runtime_assets"


# The encoder graph's tensors, in order: the log-mel plus the six padding masks the
# runtime derives.  The exporter labels the traced inputs with these names and the
# wrapper returns them in this order, so they have to be one declaration rather than
# two lists that must be kept identical by hand.
ENCODER_INPUT_NAMES: tuple[str, ...] = (
    "mel",
    "keep_mel",
    "keep_s1",
    "keep_s2",
    "keep_s3",
    "keep_conv",
    "att_bias",
)
ENCODER_OUTPUT_NAMES: tuple[str, ...] = ("enc_proj",)


def mask_widths_for(mel_width: int) -> tuple[int, int, int]:
    """Tensor width after each of the three ``dw_striding`` stride-2 convolutions.

    The encoder graph takes one padding mask per width, so this is the one place
    the chain is defined: the spec, the runtime config and the wrapper all quote it.
    """
    width = mel_width
    widths = []
    for _ in range(3):
        width = -(-width // 2)
        widths.append(width)
    return widths[0], widths[1], widths[2]


@dataclass(frozen=True)
class BucketGeometry:
    """Static shapes of one encoder bucket.

    ``mel_width`` is what the runtime pads to; it always carries one trailing
    all-zero frame (NeMo's ``processed_signal`` convention), so the *valid* frame
    count of a full bucket is ``mel_width - 1``.
    """

    key: int
    duration_seconds: float
    samples: int
    mel_width: int
    encoder_frames: int
    encoder_valid_frames: int
    # Tensor widths after each of the three stride-2 convolutions; the encoder
    # graph takes one padding mask per width.
    mask_widths: tuple[int, int, int]


def bucket_geometry(duration_seconds: float) -> BucketGeometry:
    samples = int(round(duration_seconds * 16000))
    mel_valid = samples // SAMPLES_PER_MEL_FRAME
    mel_width = mel_valid + 1
    widths = mask_widths_for(mel_width)
    return BucketGeometry(
        key=mel_width,
        duration_seconds=duration_seconds,
        samples=samples,
        mel_width=mel_width,
        encoder_frames=widths[2],
        encoder_valid_frames=-(-mel_valid // SUBSAMPLE_FACTOR),
        mask_widths=(widths[0], widths[1], widths[2]),
    )


def align(value: int, alignment: int = ALIGNMENT) -> int:
    """Round up to the NPU vector width (8198 -> 8256)."""
    return -(-value // alignment) * alignment


@dataclass(frozen=True)
class ParakeetTDTConfig:
    model_dir: str
    bucket_seconds: tuple[float, ...]
    d_model: int
    n_layers: int
    n_heads: int
    pred_hidden: int
    pred_layers: int
    vocab_size: int
    durations: tuple[int, ...]
    max_symbols: int
    sample_rate: int
    encoder_int8: bool
    decoder_joint_int8: bool
    # 8198 is not a multiple of the 64-wide vector unit; padding the joint head
    # keeps the output tensor aligned without touching the first 8198 logits.
    pad_logits_to_alignment: bool

    @property
    def blank_id(self) -> int:
        return self.vocab_size

    @property
    def logits_dim(self) -> int:
        return self.vocab_size + 1 + len(self.durations)

    @property
    def head_dim(self) -> int:
        return align(self.logits_dim) if self.pad_logits_to_alignment else self.logits_dim

    @property
    def buckets(self) -> tuple[BucketGeometry, ...]:
        return tuple(bucket_geometry(seconds) for seconds in self.bucket_seconds)

    @property
    def max_bucket_seconds(self) -> float:
        return max(self.bucket_seconds)


MODELS: dict[str, ParakeetTDTConfig] = {
    "parakeet_tdt_0.6b_v3": ParakeetTDTConfig(
        # Upstream release id; the exporter needs --model-dir pointing at a local
        # directory holding the .nemo archive.
        model_dir="nvidia/parakeet-tdt-0.6b-v3",
        bucket_seconds=(10.0, 30.0, 60.0),
        d_model=1024,
        n_layers=24,
        n_heads=8,
        pred_hidden=640,
        pred_layers=2,
        vocab_size=8192,
        durations=(0, 1, 2, 3, 4),
        max_symbols=10,
        sample_rate=16000,
        encoder_int8=True,
        decoder_joint_int8=True,
        pad_logits_to_alignment=True,
    ),
}


def _export_mel_frontend(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    sample_rate: int = 16000,
) -> str:
    from .parakeet_tdt_mel_export import export_component

    return export_component(
        model_dir=model_dir,
        model_name=model_name,
        output_dir=output_dir,
        sample_rate=sample_rate,
    )


def build_cpu_onnx_and_runtime_specs(cfg: ParakeetTDTConfig) -> list[ComponentSpec]:
    staged = f"{RUNTIME_ASSET_DIRNAME}/"
    return [
        ComponentSpec(
            name="mel_frontend",
            kind="cpu_onnx",
            export_fn=_export_mel_frontend,
            params={"sample_rate": cfg.sample_rate},
        ),
        ComponentSpec(
            name="runtime_assets",
            kind="runtime",
            assets=(
                AssetSpec(f"{staged}{EMBEDDING_ASSET}", EMBEDDING_ASSET, required=True),
                *(
                    AssetSpec(f"{staged}{target}", target, required=True)
                    for target in TOKENIZER_ASSETS.values()
                ),
            ),
        ),
    ]
