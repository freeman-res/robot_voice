"""Speech utilities. Only curated Russian KB facts can be stored on disk."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import wave
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
PROFILE = (
    "Ты Кузьмич, голосовой помощник Тимирязевской академии (РГАУ-МСХА имени К. А. Тимирязева). "
    "Помогаешь студентам и гостям разобраться в растениеводстве и узнать об академии. "
    "Говори по-русски, на вы, коротко и естественно, без разметки, тегов и описания жестов. "
    "Используй контекст предыдущего вопроса. Если данных нет, скажи об этом. "
    "Не выдумывай факты, расписание, показания датчиков и действия робота."
)
GREETING = "Здравствуйте! Я Кузьмич, голосовой помощник Тимирязевской академии. О чём хотите узнать?"
STARTUP = "Готов к работе. Скажите «Привет», чтобы начать разговор."


def mic_device(value):
    value = value.strip()
    if not value:
        raise ValueError("Укажите индекс или название устройства sounddevice")
    return int(value) if value.isdecimal() else value


def spoken(text):
    # Avoid accent markup for engines that read '+' literally.
    text = re.sub(r'\bРГАУ[-– ]МСХА\b', 'Российский государственный аграрный университет', text)
    text = re.sub(r'\bК\.\s*А\.\s*Тимирязева\b', 'Климента Аркадьевича Тимирязева', text)
    def expand(match):
        digits, unit = match.groups()
        n = int(digits[-2:])
        i = 2 if 11 <= n <= 14 else 0 if n % 10 == 1 else 1 if n % 10 in (2, 3, 4) else 2
        forms, suffix = (("градус", "градуса", "градусов"), "Цельсия") if unit.startswith("°") else (
            ("килограмм", "килограмма", "килограммов"), "на гектар")
        return " ".join((digits, forms[i], suffix))
    text = re.sub(r'(?<![\d.,])(\d+)\s*(°[CС]|кг/га)\b', expand, text)
    return text


def remember(llm, query, answer, turns, enabled):
    if not enabled or turns < 1:
        llm.clear_history()
        return
    history = llm.chat_history
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": answer})
    while len(history) > 2 * turns:
        if hasattr(history, "popleft"):
            history.popleft()
        else:
            history.pop(0)


def utterances(iterator, streaming):
    if streaming:
        yield from iterator
    else:
        whole = " ".join(x.strip() for x in iterator if x and x.strip())
        if whole:
            yield whole


@lru_cache(maxsize=4)
def _model_hash(path, size, stamp):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_path(fact, root=None):
    if os.environ.get("VOICE_EDU_KB_WAV", "1") != "1":
        return None
    if not isinstance(fact, dict) or fact.get("language", "ru") != "ru":
        return None
    key = fact.get("fact_id")
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", key):
        return None
    if os.environ.get("VOICE_ENGINE_TTS", "silero") != "silero":
        return None
    settings = {k: v for k, v in os.environ.items()
                if k.startswith(("VOICE_ENGINE_SILERO_", "VOICE_ENGINE_TTS_", "VOICE_ENGINE_RU_"))}
    model = os.environ.get("VOICE_ENGINE_SILERO_MODEL_FILE")
    if model:
        info = Path(model).stat()
        settings["weights"] = _model_hash(model, info.st_size, info.st_mtime_ns)
    payload = json.dumps([1, settings, spoken(fact["response_text"])], sort_keys=True)
    tag = hashlib.sha256(payload.encode()).hexdigest()[:24]
    return (root or ROOT) / "kb_voice" / (key+"-"+tag+".wav")


def valid_wav(path):
    if not path or not path.is_file() or path.is_symlink():
        return False
    try:
        with wave.open(str(path), 'rb') as src:
            n = src.getnframes()
            if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 16000):
                return False
            if not 0 < n <= 16000 * 180:
                return False
            data = src.readframes(n)
            return len(data) == n*2 and any(data)
    except (OSError, EOFError, wave.Error):
        return False


def publish(src, dest):
    if dest.parent.is_symlink():
        raise OSError("kb_voice must be a real directory")
    dest.parent.mkdir(exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=str(dest.parent), delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        shutil.copyfile(src, tmp_path)
        if not valid_wav(tmp_path):
            raise ValueError("Expected non-empty WAV PCM16 mono 16 kHz")
        os.replace(str(tmp_path), str(dest))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


async def answer(assistant, fact, query, turns, context, log, play=True, root=None):
    text = fact["response_text"].strip()
    try:
        dest = cache_path(fact, root)
    except OSError as exc:
        log.warning("KB WAV: %s", exc)
        dest = None
    if not play and dest is None:
        raise ValueError("Не настроены Silero или VOICE_EDU_KB_WAV")
    temporary = None
    try:
        if valid_wav(dest):
            wav = str(dest)
            state = "hit"
        else:
            temporary = await assistant._run_tts(spoken(text), "ru")
            wav = temporary
            state = "live"
            if dest is not None:
                try:
                    publish(temporary, dest)
                    state = "created"
                except (OSError, ValueError) as exc:
                    if not play:
                        raise
                    log.warning("KB WAV: %s", exc)
        if play:
            await assistant._play(wav)
            remember(assistant.llm, query, text, turns, context)
        return state
    finally:
        if temporary and Path(temporary).is_file() and Path(temporary) != dest:
            Path(temporary).unlink()


async def special_mode(assistant, mode, log, turns, context):
    """Deliberately no network commands, gesture input or robot control."""
    if mode == "prepare":
        counts = {"hit": 0, "created": 0, "failed": 0}
        for key, row in assistant.kb_cache.facts.items():
            try:
                result = await answer(assistant, {"fact_id": key, "response_text": row["body"]},
                                      "", turns, context, log, play=False)
                counts[result] += 1
            except Exception:
                counts["failed"] += 1
                log.exception("Ошибка озвучки %s", key)
        print(counts)
        if counts["failed"] or not sum(counts.values()):
            raise RuntimeError("Не все ответы подготовлены")
        return
    if mode != "operator":
        raise ValueError("VOICE_EDU_MODE: voice, prepare, operator")
    print("Оператор. Текст — озвучить, /kb ВОПРОС — поиск, /quit — выход.")
    while True:
        try:
            line = input("Реплика > ").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if not line:
            continue
        if line.startswith("/kb "):
            question = line[4:].strip()
            hit = assistant.kb_cache.search(question, "ru")
            if hit:
                print(hit["response_text"])
                await answer(assistant, hit, question, turns, context, log)
            else:
                print("Нет уверенного совпадения.")
            continue
        if line.startswith("/") or len(line) > 400:
            print("Введите текст до 400 символов, /kb ВОПРОС или /quit.")
            continue
        wav = await assistant._run_tts(spoken(line), "ru")
        try:
            await assistant._play(wav)
        finally:
            Path(wav).unlink(missing_ok=True)
