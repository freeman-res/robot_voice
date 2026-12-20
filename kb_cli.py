#!/usr/bin/env python3
"""Check the actual knowledge-base search from text without any robot/model."""
import argparse
import json
from knowledge_base import KnowledgeBase


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query", nargs="*")
    p.add_argument("--list", action="store_true", help="Show categories")
    p.add_argument("--semantic", action="store_true", help="Use a verified local FAISS index if present")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    kb = KnowledgeBase(semantic=args.semantic)
    if args.list:
        print(json.dumps(kb.data["meta"], ensure_ascii=False, indent=2))
        return 0
    if not args.query:
        p.error("Provide a Russian query or --list")
    answer = kb.search(" ".join(args.query), "ru")
    if args.json:
        print(json.dumps(answer, ensure_ascii=False, indent=2))
    elif answer:
        print("{} — {} ({}, {})".format(answer["fact_id"], answer["matched_query"], answer["match_type"], answer["similarity"]))
        print(answer["response_text"])
        print("Источник: " + answer["source"])
    else:
        print("Нет достаточно точного факта; ассистент переходит к обычной LLM.")
    return 0 if answer else 1


if __name__ == "__main__":
    raise SystemExit(main())
