#!/usr/bin/env python3
"""Build optional local FAISS search for the current authoritative KB.

No LLM, TTS, internet, or robot calls. One index row per title/alias.
"""
import hashlib
import json
import os
from pathlib import Path
from runtime_config import ROOT, configure
from knowledge_base import load_dump, fingerprint_model


def main():
    configure()
    model_dir = Path(os.environ["VOICE_ENGINE_EMBEDDER_MODEL"])
    if not (model_dir / "modules.json").is_file():
        print("Local embedding model missing; lexical search works without it.")
        return 1
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        print("Optional semantic dependencies unavailable: {}. Lexical search remains enabled.".format(exc))
        return 1
    data, digest = load_dump(ROOT / "kb_dump.json")
    texts, ids = [], []
    for row in data["facts"]:
        for phrase in dict.fromkeys([row["title"]] + row.get("aliases", [])):
            texts.append(phrase)
            ids.append(row["id"])
    model_fingerprint = fingerprint_model(model_dir)
    model = SentenceTransformer(str(model_dir), device="cpu")
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    index_tmp = ROOT / "kb_index.faiss.tmp"
    faiss.write_index(index, str(index_tmp))
    meta = {"version": 1, "dump_sha256": digest, "model_sha256": model_fingerprint,
            "index_sha256": hashlib.sha256(index_tmp.read_bytes()).hexdigest(), "vector_ids": ids,
            "dimension": int(vectors.shape[1])}
    manifest_tmp = ROOT / "kb_semantic_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    index_tmp.replace(ROOT / "kb_index.faiss")
    manifest_tmp.replace(ROOT / "kb_semantic_manifest.json")
    print("Built {} vectors for {} facts using local model.".format(len(ids), len(data["facts"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
