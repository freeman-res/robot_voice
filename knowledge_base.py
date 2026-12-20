"""Local Russian fact retrieval. Pure Python lexical search; optional local FAISS.

JSON is authoritative. An old or mismatched vector index cannot return old facts.
No model download, network access or pickle deserialization is required.
"""
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)
STOP = set("а и в во на о об обо по из у к ко с со для до от за ли же вот это этот эта эти то так как что кто когда где почему зачем какой какая какое какие чем сколько расскажи скажи объясни пожалуйста можешь ты мне нам про узнать немного подробнее такое такой такая название называется привет кузьмич робот вопрос информация сейчас назови смысл значение имеет имеют пожалуйста вообще коротко простыми словами значит означает был была были знаешь знаем знаю целями целью цель целях делать сделать нужно надо".split())
# Conservative stemming for Russian inflection, not a linguistic lemmatizer.
ENDINGS = tuple(sorted(set("иями ями ами остью ениями ениях ение ения ений ению иями ового евого ого ему ому ыми ими ыми ями иях ах ях ам ям ий ый ой ая яя ое ее ые ие ую юю ом ем ым им ов ев ей ий ы и а я у ю е о ь".split()), key=len, reverse=True))


def normalize(text):
    return " ".join(re.findall(r"[а-яa-z0-9]+", str(text).lower().replace("ё", "е")))


def stem(word):
    # A small domain synonym map improves Russian inflection and ASR spelling.
    for prefix, canonical in (("тимирязев", "тимирязев"), ("черед", "черед"),
                              ("азотфикс", "азотфикс"), ("рассчит", "расчет"),
                              ("рассчёт", "расчет"), ("расчет", "расчет"),
                              ("посчит", "расчет"), ("вычисл", "расчет"),
                              ("суш", "суш"), ("сух", "суш")):
        if word.startswith(prefix):
            return canonical
    if word in {"семян", "семени", "семенами", "семенах"}:
        return "семен"
    if not re.fullmatch(r"[а-я]+", word) or len(word) < 5:
        return word
    for suffix in ENDINGS:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def tokens(text):
    return [stem(w) for w in normalize(text).split() if w not in STOP and len(w) > 1]


def historical_intent(text):
    value = normalize(text)
    if re.search(r"\b(когда|в каком году|год|дата)\b", value) and re.search(r"основ|откры|созда|появ|возник|постро", value):
        return "date"
    if re.search(r"\b(кто|кем)\b", value) and re.search(r"основ|откры|созда", value):
        return "founder"
    if "что такое" in value:
        return "definition"
    return None


def load_dump(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    rows = data.get("facts")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Knowledge base must contain a nonempty facts array")
    ids = set()
    for row in rows:
        if not all(row.get(k) for k in ("id", "title", "body", "source")) or row["id"] in ids:
            raise ValueError("Missing knowledge metadata or duplicate fact id")
        ids.add(row["id"])
    return data, hashlib.sha256(raw).hexdigest()


class KnowledgeBase:
    def __init__(self, path=ROOT / "kb_dump.json", semantic=True):
        self.path = Path(path)
        self.data, self.digest = load_dump(self.path)
        self.facts = {row["id"]: row for row in self.data["facts"]}
        self._docs = {}
        self._aliases = {}
        self._df = Counter()
        for row in self.facts.values():
            aliases = [row["title"]] + row.get("aliases", [])
            weights = Counter()
            for t in set(tokens(" ".join(aliases))):
                weights[t] += 3
            for t in set(tokens(" ".join(row.get("keywords", [])))):
                weights[t] += 2
            # Answer words help retrieval, but cannot alone trigger a fact.
            body_tokens = set(tokens(row["body"]))
            for t in body_tokens:
                weights[t] += 0.30
            title_tokens = set(tokens(" ".join(aliases + row.get("keywords", []))))
            self._docs[row["id"]] = (weights, title_tokens)
            self._df.update(weights.keys())
            for alias in aliases:
                key = normalize(alias)
                if key:
                    self._aliases.setdefault(key, set()).add(row["id"])
        self._semantic_requested = semantic and os.environ.get("VOICE_ENGINE_KB_SEMANTIC", "auto").lower() != "false"
        self._semantic_loaded = False
        self._embedder = self._index = self._vector_ids = None

    def __len__(self):
        return len(self.facts)

    def _idf(self, t):
        return math.log(1 + (len(self.facts) - self._df[t] + .5) / (self._df[t] + .5))

    def _result(self, fact_id, match_type, score):
        row = self.facts[fact_id]
        return {"fact_id": fact_id, "response_text": row["body"], "audio_path": None,
                "matched_query": row["title"], "similarity": round(float(score), 4),
                "language": "ru", "match_type": match_type, "source": row["source"], "sources": row.get("sources", [row["source"]]),
                "category": row.get("category", "")}

    def lexical_candidates(self, text):
        q = set(tokens(text))
        if not q:
            return []
        denominator = sum(self._idf(t) for t in q)
        found = []
        intent = historical_intent(text)
        for fid, (weights, title_tokens) in self._docs.items():
            row = self.facts[fid]
            row_intent = historical_intent(row["title"])
            # Prevent dates/biographies from masquerading as definitions and vice versa.
            if intent == "date" and row_intent != "date":
                continue
            if intent == "founder" and row_intent == "date":
                continue
            if intent == "definition" and row_intent in {"date", "founder"}:
                continue
            title_matched = q & title_tokens
            if not title_matched:
                continue
            coverage = sum(self._idf(t) for t in q & weights.keys()) / denominator
            title_coverage = sum(self._idf(t) for t in title_matched) / denominator
            if coverage < 0.58 or title_coverage < 0.40:
                continue
            score = sum(self._idf(t) * min(weights[t], 3.0) / 3.0 for t in q & weights.keys()) / denominator
            # Tie-break in favour of a short, precise alias rather than a broad topic.
            alias_score = 0.0
            phrase_score = 0.0
            for alias in [row["title"]] + row.get("aliases", []):
                a = set(tokens(alias))
                if a:
                    alias_score = max(alias_score, len(a & q) / len(a | q))
                    if len(a) >= 2 and a <= q:
                        phrase_score = max(phrase_score, min(1.0, len(a) / len(q)))
            found.append((score * .70 + alias_score * .20 + phrase_score * .10, fid))
        return sorted(found, key=lambda x: (-x[0], str(x[1])))

    def _load_semantic(self):
        if self._semantic_loaded:
            return
        self._semantic_loaded = True
        if not self._semantic_requested:
            return
        manifest = self.path.with_name("kb_semantic_manifest.json")
        index_file = self.path.with_name("kb_index.faiss")
        model_dir = Path(os.environ.get("VOICE_ENGINE_EMBEDDER_MODEL", ROOT / "models" / "sentence_transformer"))
        if not all(p.exists() for p in (manifest, index_file, model_dir / "modules.json")):
            return
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if (meta.get("dump_sha256") != self.digest or meta.get("model_sha256") != fingerprint_model(model_dir)
                    or meta.get("index_sha256") != hashlib.sha256(index_file.read_bytes()).hexdigest()):
                log.warning("KB vector index is stale or built with a different embedder; lexical mode")
                return
            import faiss
            from sentence_transformers import SentenceTransformer
            index = faiss.read_index(str(index_file))
            ids = meta["vector_ids"]
            if index.ntotal != len(ids) or not all(fid in self.facts for fid in ids):
                raise ValueError("KB vector id mismatch")
            embedder = SentenceTransformer(str(model_dir), device="cpu")
            if embedder.get_sentence_embedding_dimension() != index.d:
                raise ValueError("KB embedding dimension mismatch")
            self._embedder, self._index, self._vector_ids = embedder, index, ids
        except Exception as exc:
            log.warning("KB semantic search unavailable: %s", exc)

    def warmup(self):
        self._load_semantic()

    def search(self, text, language=None):
        if language and language != "ru":
            return None
        exact = self._aliases.get(normalize(text), set())
        if len(exact) == 1:
            return self._result(next(iter(exact)), "exact", 1.0)
        norm = normalize(text)
        # The source corpus is reference knowledge, not a site-specific recommendation engine.
        if re.search(r"\b(какой|какую|какие)\b.*\b(сорт|сорта|гибрид)\b.*\b(выбрать|купить|посеять|сажать)\b", norm):
            return None
        q = tokens(text)
        if not q:
            return None
        candidates = self.lexical_candidates(text)
        if candidates:
            score, fid = candidates[0]
            if score >= .54 and (len(candidates) == 1 or score - candidates[1][0] >= .035):
                return self._result(fid, "lexical", score)
        self._load_semantic()
        if self._index is not None:
            try:
                vec = self._embedder.encode([text], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
                scores, rows = self._index.search(vec, min(12, self._index.ntotal))
                best = {}
                for score, pos in zip(scores[0], rows[0]):
                    if pos >= 0:
                        fid = self._vector_ids[int(pos)]
                        best[fid] = max(float(score), best.get(fid, -1))
                ordered = sorted(best.items(), key=lambda p: -p[1])
                if ordered:
                    fid, score = ordered[0]
                    # Require some topic overlap even for a semantic match.
                    overlap = set(q) & self._docs[fid][1]
                    intent = historical_intent(text)
                    ri = historical_intent(self.facts[fid]["title"])
                    if (intent == "date" and ri != "date") or (intent in {"founder", "definition"} and ri == "date"):
                        return None
                    if overlap and score >= .82 and (len(ordered) == 1 or score - ordered[1][1] >= .025):
                        return self._result(fid, "semantic", score)
            except Exception as exc:
                log.warning("KB semantic query failed: %s", exc)
        return None


def fingerprint_model(directory):
    """Fingerprint all regular model files; prevents silently reusing old vectors."""
    directory = Path(directory)
    h = hashlib.sha256()
    for file in sorted(p for p in directory.rglob("*") if p.is_file() and ".git" not in p.parts):
        h.update(file.relative_to(directory).as_posix().encode("utf-8"))
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


class EmptyConversationCache:
    def search(self, *_args):
        return None
    def warmup(self):
        return None
    def put(self, *_args):
        return None
