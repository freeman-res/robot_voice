import ast
import json
import os
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from runtime_config import ROOT, configure
from pcm_tools import read_g1_wav, write_pcm16, convert_samples


def test_offline_profile_forces_safety_invariants():
    env = configure({"VOICE_ENGINE_ENABLE_GESTURES": "true", "HF_HUB_OFFLINE": "0",
                     "VOICE_ENGINE_SAVE_AUDIO_CACHE": "true", "VOICE_ENGINE_ENABLE_SCENE_ANALYSIS": "true"})
    assert env["VOICE_ENGINE_ENABLE_GESTURES"] == "false"
    assert env["VOICE_ENGINE_ENABLE_SCENE_ANALYSIS"] == "false"
    assert env["VOICE_ENGINE_SAVE_AUDIO_CACHE"] == "false"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["VOICE_ENGINE_MIC_CONTROL_RPC"] == "false"
    assert env["VOICE_ENGINE_AUDIO"] == "g1"
    assert env["VOICE_ENGINE_TTS_OUTPUT_SAMPLE_RATE"] == "16000"
    assert env["VOICE_ENGINE_SILERO_SPEAKER"] == "aidar"


def test_config_preserves_safe_overrides():
    env = configure({"VOICE_ENGINE_MIC_LOCAL_IP": "192.168.123.100", "VOICE_ENGINE_LLM_GPU_LAYERS": "0"})
    assert env["VOICE_ENGINE_MIC_LOCAL_IP"] == "192.168.123.100"
    assert env["VOICE_ENGINE_LLM_GPU_LAYERS"] == "0"
    assert Path(env["VOICE_ENGINE_LLM_MODEL"]).is_absolute()


def test_pcm_roundtrip(tmp_path):
    data = b"\x00\x00\x01\x00\xff\xff" * 512
    file = tmp_path / "sample.wav"
    write_pcm16(file, data)
    assert read_g1_wav(file) == (data, 16000)


@pytest.mark.parametrize("rate,channels,width", [(24000,1,2), (16000,2,2), (16000,1,1)])
def test_wrong_audio_format_rejected(tmp_path, rate, channels, width):
    file = tmp_path / "bad.wav"
    with wave.open(str(file), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(b"\0" * 32)
    with pytest.raises(ValueError):
        read_g1_wav(file)


def test_resampling_and_peak():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    source = np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)
    data = convert_samples(source, 48000, 16000)
    output = np.frombuffer(data, dtype="<i2")
    assert len(output) == 16000
    assert 27000 < int(np.max(np.abs(output))) < 28000


def test_resampling_silence_and_invalid():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    assert convert_samples(np.zeros(48), 48000, 16000) == b"\0" * 32
    with pytest.raises(ValueError):
        convert_samples([float("nan")], 16000, 16000)


def test_pid_reuse_is_not_signalled(monkeypatch, tmp_path):
    import voice_runtime as runtime
    file = tmp_path / "runtime.pid"
    file.write_text(json.dumps({"pid": 12345, "start": "original"}))
    monkeypatch.setattr(runtime, "PID_FILE", file)
    monkeypatch.setattr(runtime, "proc_identity", lambda pid: "new")
    signal = Mock()
    monkeypatch.setattr(runtime.os, "kill", signal)
    assert runtime.stop() == 1
    signal.assert_not_called()


def test_scripts_do_not_mutate_system():
    for name in ("setup.sh", "start.sh", "stop.sh"):
        source = (ROOT / name).read_text()
        commands = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
        assert "sudo " not in commands
        assert "apt-get" not in commands
        assert "jetson_clocks" not in commands
        assert "nvpmodel -m" not in commands
        assert "pkill" not in commands and "pgrep" not in commands


def test_python38_grammar():
    for path in ROOT.rglob("*.py"):
        if any(part in (".venv", "wheelhouse", "models", "runtimes") for part in path.parts):
            continue
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path), feature_version=(3, 8))


def test_wheelhouse_lock(tmp_path):
    import zipfile
    from wheelhouse_lock import build_lock
    wheel = tmp_path / "example-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("example-1.0.dist-info/METADATA", "Name: example\nVersion: 1.0\n")
    lock = build_lock(tmp_path)
    assert lock.startswith("example==1.0 --hash=sha256:")
    assert len(lock.strip().split(":")[-1]) == 64


def test_audio_sdk_mock_no_hardware(monkeypatch):
    pytest.importorskip("torch")
    from audio_io import G1AudioClientWrapper
    obj = object.__new__(G1AudioClientWrapper)
    obj.client = Mock()
    obj.client.PlayStream.return_value = (0, {})
    obj._recording_started = False
    obj.stop_recording()
    obj.client.StopRecording.assert_not_called()
    monkeypatch.setattr("audio_io.time.sleep", lambda _: None)
    assert obj.play_stream(b"\x00\x00" * 17000, 16000)
    assert obj.client.PlayStream.call_count == 2
    chunks = [call.args[2] for call in obj.client.PlayStream.call_args_list]
    assert b"".join(chunks) == b"\x00\x00" * 17000
    with pytest.raises(ValueError):
        obj.play_stream(b"\x00\x00", 24000)
    obj.client.PlayStream.return_value = (-1, {})
    assert not obj.play_stream(b"\x00\x00", 16000)


def test_dialogue_pipeline_with_fake_models(monkeypatch, tmp_path):
    """Exercise the actual legacy orchestrator, not model inference."""
    import asyncio
    import importlib
    import sys
    import types
    calls = {"stt": 0, "llm": [], "speech": [], "played": []}
    assistant = None

    class Listener:
        def __init__(self, *a, **kw):
            self.n = 0
        def start(self):
            pass
        def close(self):
            pass
        def listen_for_phrase(self):
            self.n += 1
            if self.n <= 2:
                return b"audio fixture"
            assistant._running = False
            return None

    class Player:
        def __init__(self, *a, **kw):
            pass
        def play(self, path):
            assert read_g1_wav(path)[1] == 16000
            calls["played"].append(path)

    class STT:
        backend_type = "gigastt"
        def __init__(self, *a, **kw):
            pass
        def supported_tts_languages(self):
            return ("ru",)
        def warmup(self):
            pass
        def transcribe(self, data, lang):
            calls["stt"] += 1
            return (("привет, расскажи анекдот" if calls["stt"] == 1 else "что такое севооборот"), "ru")

    class Cache:
        def __init__(self, *a, **kw):
            pass
        def warmup(self):
            pass
        def search(self, query, lang):
            if query == "база знаний":
                return {"response_text": "Точный ответ из базы знаний.", "audio_path": "/old/missing.wav"}
            return None
        def put(self, *a):
            raise AssertionError("Conversation cache must be disabled")

    class LLM:
        def __init__(self, *a, **kw):
            self.chat_history = []
        @staticmethod
        def _clean_final_answer(text):
            return text
        def generate_stream(self, text, lang):
            calls["llm"].append(text)
            yield "Ответ локальной модели."
        def clear_history(self):
            self.chat_history.clear()
        def close(self):
            pass

    class TTS:
        def __init__(self, *a, **kw):
            pass
        def validate_languages(self, langs):
            pass
        def warmup(self):
            pass
        def synthesize(self, text, lang, path):
            calls["speech"].append(text)
            write_pcm16(path, b"\0\0" * 128)

    modules = {
        "audio_io": dict(AudioListener=Listener, AudioPlayer=Player, LocalAudioPlayer=Player,
                         SharedRobotState=lambda: object(), AudioConfig=lambda **kw: object()),
        "stt_engine": dict(STTEngine=STT), "semantic_cache": dict(SemanticCache=Cache),
        "tts_engine": dict(TTSEngine=TTS), "llm_engine": dict(LLMEngine=LLM),
    }
    for name, attrs in modules.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("VOICE_ENGINE_AUDIO", "local")
    monkeypatch.setenv("VOICE_ENGINE_ENABLE_INTERRUPT", "false")
    monkeypatch.setenv("VOICE_ENGINE_ENABLE_PLAYBACK", "true")
    monkeypatch.setenv("VOICE_ENGINE_USE_TRIGGERS", "true")
    monkeypatch.setenv("VOICE_ENGINE_KB_SEMANTIC", "false")
    monkeypatch.delitem(sys.modules, "main", raising=False)
    monkeypatch.setenv("VOICE_ENGINE_ENABLE_CONTEXT", "true")
    monkeypatch.setenv("VOICE_EDU_MODE", "voice")
    monkeypatch.setenv("VOICE_EDU_KB_WAV", "0")
    mod = importlib.import_module("main")
    for name in ("CACHE_WAV_DIR", "CACHE_ANALYZ_WAV_DIR", "KB_CACHE_WAV_DIR"):
        monkeypatch.setattr(mod, name, tmp_path / name)
    assistant = mod.VoiceAssistant()
    asyncio.run(assistant.run())
    assert calls["stt"] == 2
    assert calls["llm"] == ["привет, расскажи анекдот"]
    assert "Ответ локальной модели." in calls["speech"]
    from knowledge_base import KnowledgeBase
    expected = KnowledgeBase(semantic=False).search("что такое севооборот")["response_text"]
    assert expected in calls["speech"]
    assert assistant.llm.chat_history[-2:] == [
        {"role": "user", "content": "что такое севооборот"},
        {"role": "assistant", "content": expected},
    ]
    assert len(calls["played"]) == 3
    assert all(not Path(p).exists() for p in calls["played"])
