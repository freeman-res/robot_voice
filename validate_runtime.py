#!/usr/bin/env python3
"""Fail-fast, read-only preflight. No imports of heavy models by default."""
import importlib.util
import os
import platform
import sys
from pathlib import Path
from runtime_config import ROOT, configure


def check(env=None):
    env = configure() if env is None else configure(env)
    errors = []

    def file(path):
        if not Path(path).is_file() or Path(path).stat().st_size == 0:
            errors.append("Missing file: " + str(path))

    def module(name):
        try:
            present = importlib.util.find_spec(name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            present = False
        if not present:
            errors.append("Missing module: " + name)

    print("Runtime: {} / {} / Python {}".format(platform.system(), platform.machine(), platform.python_version()))
    # No imports of untrusted model or SDK code; these checks do not prove inference.
    for name in ("numpy", "scipy", "torch", "llama_cpp"):
        module(name)
    backend = env["VOICE_ENGINE_STT_BACKEND"]
    if backend == "gigastt":
        module("gigastt_uniffi")
        model = Path(env["VOICE_ENGINE_GIGASTT_MODEL_DIR"])
        for name in ("v3_rnnt_encoder_int8.onnx", "v3_rnnt_decoder.onnx", "v3_rnnt_joint.onnx", "v3_vocab.txt"):
            file(model / name)
    elif backend == "whisper":
        module("faster_whisper")
        file(Path(env.get("VOICE_ENGINE_WHISPER_MODEL", ROOT / "models" / "whisper_small")) / "model.bin")
    else:
        errors.append("Unsupported STT backend in tested voice profile: " + backend)
    file(env["VOICE_ENGINE_LLM_MODEL"])
    file(Path(env["VOICE_ENGINE_VAD_REPO"]) / "hubconf.py")
    file(ROOT / "kb_dump.json")
    try:
        from knowledge_base import load_dump
        data, _ = load_dump(ROOT / "kb_dump.json")
        print("[OK] Knowledge base: {} facts".format(len(data["facts"])))
    except (ValueError, OSError) as exc:
        errors.append("Invalid knowledge base: " + str(exc))
    if env["VOICE_ENGINE_TTS"] == "silero":
        file(env["VOICE_ENGINE_SILERO_MODEL_FILE"])
        if env["VOICE_ENGINE_TTS_FALLBACK_PIPER"] not in ("0", "false"):
            file(env.get("PIPER_BINARY", ROOT / "piper" / "piper"))
    elif env["VOICE_ENGINE_TTS"] == "piper":
        file(env.get("PIPER_BINARY", ROOT / "piper" / "piper"))
    else:
        errors.append("TTS backend not supported by voice preflight: " + env["VOICE_ENGINE_TTS"])
    if env["VOICE_ENGINE_AUDIO"] == "g1":
        if env.get("VOICE_EDU_USB_INPUT", "").strip():
            module("sounddevice")
        if env["VOICE_ENGINE_TTS_OUTPUT_SAMPLE_RATE"] != "16000":
            errors.append("G1 audio output requires 16000 Hz")
        module("unitree_sdk2py")
        module("cyclonedds")
    elif env["VOICE_ENGINE_AUDIO"] == "local":
        module("sounddevice")
    else:
        errors.append("Unknown audio backend: " + env["VOICE_ENGINE_AUDIO"])
    for error in errors:
        print("[FAIL] " + error)
    if errors:
        print("Not ready: {} issue(s). No model, audio, or robot service was started.".format(len(errors)))
        return 1
    print("[OK] Files and package metadata found; actual model and audio smoke tests are still required.")
    return 0


if __name__ == "__main__":
    sys.exit(check())
