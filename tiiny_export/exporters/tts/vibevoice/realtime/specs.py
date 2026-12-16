"""The released 0.5B checkpoint: four text layers, twenty TTS layers, one streaming decoder."""

MODEL_TYPE = "vibevoice_realtime_0.5b"
DEFAULT_MODEL_DIR = "microsoft/VibeVoice-Realtime-0.5B"
OUTPUT_NAME = "VibeVoice-Realtime"
HIDDEN_SIZE = 896
CACHE_CAPACITY = 8192
TEXT_WINDOW = 5
TEXT_KEY_TARGET = 8.0
SPEECH_WINDOW = 6
REPLAY_WINDOW = 16
DIFFUSION_STEPS = 5
LANGUAGE_LAYERS = {"text_model": 4, "tts_model": 20}
UPSTREAM_REVISION = "16fb2cb1217c9934a886e1948ffb06120caa2df5"
