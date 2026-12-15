"""VibeVoice graph inventory and host runtime responsibilities."""

MODEL_TYPE = "vibevoice_1.5b"
DEFAULT_MODEL_DIR = "microsoft/VibeVoice-1.5B"
PACKAGE_NAME = "VibeVoice-1.5B"
OUTPUT_NAME = "VibeVoice"
LANGUAGE_CONTEXT_LENGTH = 4096
LANGUAGE_PREFILL_LENGTH = 256
LANGUAGE_PREFILL_LENGTHS = (64, 128, LANGUAGE_PREFILL_LENGTH)
SPEECH_TOKEN_IDS = (151652, 151653, 151654, 151643)
LANGUAGE_LOGIT_WIDTH = 64
DIFFUSION_STEPS = 20

COMPONENT_DIRS = {
    "acoustic_tokenizer.encoder": "acoustic_encoder",
    "acoustic_tokenizer.decoder": "acoustic_decoder",
}

NPU_COMPONENTS: tuple[str, ...] = (
    "language_model",
    "diffusion_sampler",
    "acoustic_connector",
    "acoustic_tokenizer.encoder",
    "speech_feedback",
    "acoustic_tokenizer.decoder",
)

RUNTIME_COMPONENTS: tuple[str, ...] = (
    "text_tokenization",
    "audio_preprocessing",
    "speech_latent_scaling",
    "diffusion_noise_sampling",
    "token_sampling",
    "mask_rope_cache",
    "audio_chunk_scheduling",
)


def has_convolution_state(component: str) -> bool:
    return "tokenizer" in component or component == "speech_feedback"
