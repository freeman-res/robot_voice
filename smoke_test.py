#!/usr/bin/env python3
"""Independent actual-model tests; no mic, speaker, cloud, or motion services."""
import argparse
import os
import sys
import time
from pathlib import Path
from runtime_config import ROOT, configure


def main():
    configure()
    p = argparse.ArgumentParser()
    p.add_argument("module", choices=("stt", "llm", "tts", "kb", "vad"))
    p.add_argument("--wav", type=Path, help="Local 16 kHz mono PCM16 fixture for STT")
    p.add_argument("--text", default="Расскажи коротко, кто ты.")
    p.add_argument("--out", type=Path, default=ROOT / "test_output.wav")
    args = p.parse_args()
    start = time.monotonic()
    if args.module == "stt":
        if args.wav is None:
            p.error("stt requires --wav")
        import numpy as np
        from pcm_tools import read_g1_wav
        from stt_engine import STTEngine
        data, _ = read_g1_wav(args.wav)
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        engine = STTEngine(model_size=os.environ.get("VOICE_ENGINE_WHISPER_MODEL", "small"))
        text, lang = engine.transcribe(audio, language="ru")
        print(lang, text)
        if not text.strip():
            raise RuntimeError("STT fixture produced empty text")
    elif args.module == "llm":
        from llm_engine import LLMEngine
        with LLMEngine(os.environ["VOICE_ENGINE_LLM_MODEL"]) as engine:
            result = []
            for sentence in engine.generate_stream(args.text, "ru"):
                result.append(sentence)
                print(sentence, flush=True)
            if not result:
                raise RuntimeError("LLM returned no answer")
    elif args.module == "tts":
        from tts_engine import TTSEngine
        from pcm_tools import read_g1_wav
        TTSEngine(warmup_on_init=False).synthesize(args.text, "ru", str(args.out))
        data, _ = read_g1_wav(args.out)
        print("PCM16 mono 16kHz: {:.2f} s, {}".format(len(data) / 32000, args.out))
    elif args.module == "kb":
        from knowledge_base import KnowledgeBase
        cache = KnowledgeBase(ROOT / "kb_dump.json")
        print("KB entries:", len(cache))
        print("Search:", cache.search(args.text, "ru"))
    else:
        import torch
        model, utils = torch.hub.load(os.environ["VOICE_ENGINE_VAD_REPO"], "silero_vad", source="local", onnx=False)
        iterator = utils[3](model.eval(), sampling_rate=16000)
        print("VAD silence:", iterator(torch.zeros(512)))
    print("Elapsed including load: {:.2f} s".format(time.monotonic() - start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
