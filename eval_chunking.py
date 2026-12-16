"""Retrieval-only comparison of fixed-size vs structure-aware chunking on JPM's 10-K. No Gemini calls.

    python eval_chunking.py      # writes data/chunking_eval.json, then: python eval_demo.py report

A question is a hit when the text of the top 5 chunks, taken together, contains the answer (never judged by chunk_id).
Also measures chunk token counts against the embedding model's limit, and how similar different questions look
to the semantic cache.
"""
import json
import re
import statistics

import numpy as np

from cache import THRESHOLD, SemanticCache
from common import DATA, count_tokens, get_conn, norm_ws
from eval_demo import QUESTIONS
from retrieval import retrieve
from scope import extract_entity, extract_period, extract_scope

MODEL_LIMIT = 512   # bge-base input limit, including the 2 special tokens

# "main": the JPM 10-K questions from the end-to-end eval. "extra": written before this comparison was run.
MAIN = [(q["id"], q["question"], q["evidence"]) for q in QUESTIONS if q["entity"] == "JPM" and q["evidence"]]
EXTRA = [
    ("x1", "What was JPMorgan Chase's total noninterest expense in fiscal year 2025?", ["95,640"]),
    ("x2", "What was JPMorgan Chase's provision for credit losses in fiscal year 2025?", ["14,212"]),
    ("x3", "What were JPMorgan Chase's total deposits at the end of fiscal year 2025?", ["2,559,320"]),
    ("x4", "How many employees did JPMorgan Chase have at the end of fiscal year 2025?", ["318,512"]),
    ("x5", "What was JPMorgan Chase's net interest income in fiscal year 2025?", ["95,443"]),
]
# different questions with the same bank and year: the cache must NOT treat these as the same
LOOKALIKES = [
    ("What was JPMorgan Chase's net income in fiscal year 2025?", "What was JPMorgan Chase's net interest income in fiscal year 2025?"),
    ("What was JPMorgan Chase's net income in fiscal year 2025?", "What was JPMorgan Chase's total net revenue in fiscal year 2025?"),
    ("What were JPMorgan Chase's total assets at the end of fiscal year 2025?", "What were JPMorgan Chase's total deposits at the end of fiscal year 2025?"),
]


def search(question, mode):
    kw = {"entity": extract_entity(question), "chunk_mode": mode, "top_k": 5}
    year = extract_period(question)
    if year and re.fullmatch(r"20\d\d", year):
        kw["fiscal_year"] = int(year)
    return retrieve(question, **kw)


def main():
    out = {"retrieval": [], "tokens": [], "cache": []}
    for group, items in (("main", MAIN), ("extra", EXTRA)):
        for qid, question, evidence in items:
            rec = {"group": group, "id": qid, "question": question}
            for mode in ("structure", "fixed"):
                text = norm_ws(" ".join(c["content"] for c in search(question, mode)))
                rec[mode] = all(s in text for s in evidence)
            out["retrieval"].append(rec)
            print(qid, "structure", rec["structure"], "fixed", rec["fixed"], flush=True)

    rows = get_conn().execute("select source_type, entity, metadata->>'chunk_mode', content from document_chunks").fetchall()
    groups = {}
    for source, entity, mode, content in rows:
        groups.setdefault((source, entity, mode), []).append(count_tokens(content) + 2)
    for (source, entity, mode), n in sorted(groups.items()):
        out["tokens"].append({"source": source, "entity": entity, "mode": mode, "chunks": len(n),
                              "median": statistics.median(n), "max": max(n), "over_limit": sum(x > MODEL_LIMIT for x in n)})

    cache = SemanticCache()
    for a, b in LOOKALIKES:
        sim = float(np.dot(cache._vec(a), cache._vec(b)))
        out["cache"].append({"a": a, "b": b, "similarity": sim, "false_hit_before": sim >= THRESHOLD and extract_scope(a)[:3] == extract_scope(b)[:3],
                             "false_hit": sim >= THRESHOLD and extract_scope(a) == extract_scope(b)})

    (DATA / "chunking_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("tokens", "cache")}, indent=1))


if __name__ == "__main__":
    main()
