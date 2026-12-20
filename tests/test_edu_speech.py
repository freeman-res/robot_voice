"""Tests with simulated interfaces, no real robot, speech models or audio hardware."""
import asyncio
from collections import deque
import contextlib
import io
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import check_g1_mic as mic
import edu_speech as edu


class FakeAssistant:
    def __init__(self, path):
        self.path = path
        self.llm = self
        self.kb_cache = self
        self.facts = {"A02": {"body": "В 1865 году."}}
        self.chat_history = deque()
        self.played = []
        self.generated = []

    def clear_history(self):
        self.chat_history.clear()

    def search(self, question, lang):
        if question == "Когда?":
            return {"fact_id": "A02", "response_text": self.facts["A02"]["body"]}

    async def _run_tts(self, text, lang):
        self.generated.append(text)
        target = self.path / "temporary.wav"
        with wave.open(str(target), "wb") as w:
            w.setparams((1, 2, 16000, 0, 'NONE', ''))
            w.writeframes(b"\x08\x00"*1600)
        return str(target)

    async def _play(self, path):
        assert edu.valid_wav(Path(path))
        self.played.append(path)


class Update(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.bot = FakeAssistant(self.root)
        self.fact = self.bot.search("Когда?", "ru")

    def speak(self, play=True):
        return asyncio.run(edu.answer(self.bot, self.fact, "Когда?", 2, True, logging, play, self.root))

    def test_hot_cache_and_dialogue(self):
        self.assertEqual(self.speak(False), "created")
        self.assertFalse(self.bot.played or self.bot.chat_history)
        for i in range(3):
            self.assertEqual(self.speak(), "hit")
        self.assertEqual(len(self.bot.generated), 1)
        self.assertEqual(len(self.bot.chat_history), 4)
        self.assertEqual(self.bot.chat_history[-1]["content"], "В 1865 году.")
        edu.remember(self.bot, "Q", "A", 2, False)
        self.assertFalse(self.bot.chat_history)

    def test_regeneration(self):
        self.speak()
        cached = edu.cache_path(self.fact, self.root)
        self.assertTrue(edu.valid_wav(cached))
        cached.write_bytes(b"RIFF")
        self.assertEqual(self.speak(), "created")
        self.assertTrue(edu.valid_wav(cached))
        self.fact["response_text"] = "Новый текст."
        self.assertEqual(self.speak(), "created")
        os.environ["VOICE_ENGINE_SILERO_SPEAKER"] = "other"
        self.assertEqual(self.speak(), "created")
        self.assertFalse((self.root / "temporary.wav").exists())

    def test_invalid_key_or_disabled(self):
        self.fact['fact_id'] = '../q'
        self.assertEqual(self.speak(), "live")
        os.environ["VOICE_EDU_KB_WAV"] = "0"
        self.fact['fact_id'] = 'A02'
        self.assertEqual(self.speak(), "live")
        self.assertFalse((self.root/"kb_voice").exists())

    def test_bad_output(self):
        src = self.root / "empty.wav"
        src.write_bytes(b"")
        with self.assertRaises(ValueError):
            edu.publish(src, self.root / "kb_voice" / "entry.wav")
        self.assertFalse(list((self.root / "kb_voice").iterdir()))

    def test_operator(self):
        with patch("builtins.input", side_effect=["Привет", "/kb unknown", "/quit"]):
            with contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(edu.special_mode(self.bot, "operator", logging, 5, True))
        self.assertEqual(self.bot.generated, ["Привет"])
        self.assertFalse(self.bot.chat_history)
        self.assertFalse(list(self.root.rglob("*.wav")))

    def test_pcm(self):
        src = mic.Level()
        self.assertEqual(mic.summarize({}, "pc1")[0], 1)
        src.add(b"0")
        self.assertEqual(mic.summarize({"pc1":src}, "pc1")[0], 3)
        src.add(b"\0"*160)
        self.assertEqual(mic.summarize({"pc1":src}, "pc1")[0], 4)
        src.add(b"\0\x80\x00\x02")
        self.assertEqual(src.peak, 32768)
        self.assertEqual(mic.summarize({"pc1":src}, "pc1")[0], 0)
        self.assertEqual(mic.summarize({"pc2":src}, "pc1")[0], 2)

    def test_delivery(self):
        self.assertEqual(list(edu.utterances(iter(["Да.", "Нет."]), False)), ["Да. Нет."])
        self.assertEqual(next(edu.utterances(iter(["Да.", "Нет."]), True)), "Да.")

    def test_speech_units(self):
        self.assertEqual(edu.spoken("21°C, 12 кг/га, 2 °С"),
                         "21 градус Цельсия, 12 килограммов на гектар, 2 градуса Цельсия")

    def test_prebuild(self):
        with patch.object(edu, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(edu.special_mode(self.bot, "prepare", logging, 5, True))
        self.assertFalse(self.bot.played)
        self.assertEqual(self.speak(), "hit")
        self.assertEqual(len(self.bot.generated), 1)
