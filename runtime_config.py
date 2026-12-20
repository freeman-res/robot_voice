"""Offline-only voice profile for the G1 EDU+; no robot control services."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent


def configure(environ=None):
    env = os.environ if environ is None else environ
    defaults = {
        "VOICE_ENGINE_AUDIO": "g1",
        "VOICE_ENGINE_STT_BACKEND": "gigastt",
        "VOICE_ENGINE_STT_LANGUAGE": "ru",
        "VOICE_ENGINE_WHISPER_MODEL": str(ROOT / "models" / "whisper_small"),
        "VOICE_ENGINE_GIGASTT_MODEL_DIR": str(ROOT / "models" / "gigastt"),
        "VOICE_ENGINE_GIGASTT_MODEL_VARIANT": "rnnt",
        "VOICE_ENGINE_GIGASTT_PUNCTUATION": "off",
        "VOICE_ENGINE_GIGASTT_ITN": "auto",
        "VOICE_ENGINE_LLM_MODEL": str(ROOT / "models" / "qwen3_5_4b" / "Qwen3.5-4B-Instruct-Q4_K_M.gguf"),
        "VOICE_ENGINE_LLM_CTX": "2048",
        "VOICE_ENGINE_LLM_MAX_TOKENS": "256",
        "VOICE_ENGINE_LLM_GPU_LAYERS": "-1",
        "VOICE_ENGINE_LLM_FLASH_ATTN": "false",
        "VOICE_ENGINE_LLM_NO_THINK": "true",
        "VOICE_ENGINE_LLM_TEMPERATURE": "0.2",
        "VOICE_ENGINE_TTS": "silero",
        "VOICE_ENGINE_SILERO_MODEL": "v5_5_ru",
        "VOICE_ENGINE_SILERO_SPEAKER": "aidar",
        "VOICE_ENGINE_SILERO_SAMPLE_RATE": "48000",
        "VOICE_ENGINE_SILERO_DEVICE": "cpu",
        "VOICE_ENGINE_SILERO_MODEL_FILE": str(ROOT / "models" / "silero" / "v5_5_ru.pt"),
        "VOICE_ENGINE_TTS_OUTPUT_SAMPLE_RATE": "16000",
        "VOICE_ENGINE_TTS_FALLBACK_PIPER": "0",
        "VOICE_ENGINE_VAD_REPO": str(ROOT / "models" / "silero_vad"),
        "VOICE_ENGINE_EMBEDDER_MODEL": str(ROOT / "models" / "sentence_transformer"),
        "VOICE_ENGINE_EMBEDDER_DEVICE": "cpu",
        "VOICE_ENGINE_MAX_HISTORY_TURNS": "5",
        "VOICE_ENGINE_ENABLE_CONTEXT": "true",
        "VOICE_ENGINE_ENABLE_STREAMING": "true",
        "VOICE_ENGINE_ENABLE_INTERRUPT": "false",
        "VOICE_ENGINE_ENABLE_PLAYBACK": "true",
        "VOICE_ENGINE_USE_TRIGGERS": "true",
        "VOICE_ENGINE_WAKEUP_WORD": "привет",
        "VOICE_ENGINE_STOP_WORD": "стоп",
        "VOICE_ENGINE_NOISE_THRESHOLD": "0.6",
        "VOICE_ENGINE_DDS_INTERFACE": "eth0",
        "VOICE_ENGINE_MIC_LOCAL_IP": "192.168.123.164",
        "VOICE_ENGINE_MIC_MULTICAST_GROUP": "239.168.123.161",
        "VOICE_ENGINE_MIC_MULTICAST_PORT": "5555",
        "VOICE_ENGINE_MIC_SOURCE_IP": "192.168.123.161",
        "VOICE_ENGINE_MIC_CONTROL_RPC": "false",
        "VOICE_ENGINE_MAX_PHRASE_SECONDS": "25",
        "VOICE_ENGINE_PLAYBACK_COMMAND": "",
        "VOICE_ENGINE_RESYNTHESIZE_CACHE_AUDIO": "true",
        "VOICE_ENGINE_TIMEZONE": "Europe/Moscow",
        "TOKENIZERS_PARALLELISM": "false",
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    # These are invariants of the voice-only deployment, not optional defaults.
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1", "VOICE_ENGINE_ENABLE_GESTURES": "false",
                "VOICE_ENGINE_ENABLE_SCENE_ANALYSIS": "false", "VOICE_ENGINE_SAVE_AUDIO_CACHE": "false",
                "VOICE_ENGINE_OFFLINE": "true", "VOICE_ENGINE_MIC_CONTROL_RPC": "false",
                "VOICE_ENGINE_PLAYBACK_COMMAND": ""})
    return env
