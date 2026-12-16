"""Evaluation harness. Everything reported is measured by running this file.

    python eval.py build-golden            # 30 questions from the ingested data -> golden.json (needs Gemini; rate-limited)
    python eval.py retrieval               # hit@5 + retrieval latency, structure vs fixed chunking (no LLM)
    python eval.py e2e [--n 30]            # full pipeline: cache off, then cache on (paraphrases). Rate-limited, resumable.
    python eval.py scope-guard             # semantic-cache scoping check (no LLM)
    python eval.py report                  # aggregate data/eval_progress.jsonl -> EVAL_REPORT.md + eval_results.json

Progress is appended to data/eval_progress.jsonl keyed by (phase, config, question id); re-running skips finished items.
Actual spend is $0 (free tiers only). Any per-request list-price figure is a calculation from measured token counts and
the prices in LIST_PRICE_IN_PER_M / LIST_PRICE_OUT_PER_M (.env); it is not a charge.
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np

from common import DATA, ENTITIES, ROOT, get_conn, norm_ws
from ratelimit import LLM_LIMITER
from scope import extract_entity, extract_period

GOLDEN = ROOT / "golden.json"
PROGRESS = DATA / "eval_progress.jsonl"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


# ----------------------------------------------------------------------------- progress store
def load_progress():
    done = {}
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    return done


def save(rec):
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def pct(xs, p):
    return float(np.percentile(xs, p)) if xs else None


# ----------------------------------------------------------------------------- golden set
def pick_span(content, rng):
    cands = []
    for line in content.split("\n"):
        line = line.strip()
        nums = re.findall(r"\(?\$?\d[\d,]*\.?\d*\)?%?", line)
        if " | " in line and len(nums) >= 2 and 25 <= len(line) <= 200:
            cands.append(line)
        else:
            for s in SENT_RE.split(line):
                if 70 <= len(s) <= 260 and re.search(r"\d", s):
                    cands.append(s.strip())
    return rng.choice(cands) if cands else None


def gemini_json(prompt, retries=6):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for i in range(retries):
        LLM_LIMITER.acquire()
        try:
            r = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(
                temperature=0.4, response_mime_type="application/json"))
            return json.loads(r.text)
        except Exception as e:
            print("  gemini retry:", str(e)[:100].replace("\n", " "))
            time.sleep(min(10 * 2 ** i, 90))
    raise RuntimeError("gemini failed")


def build_golden(n10k=20, ncfpb=10, seed=11):
    if GOLDEN.exists():
        print("golden.json already exists; delete it to rebuild"); return
    rng = random.Random(seed)
    conn = get_conn()
    rows = conn.execute("""select chunk_id, doc_id, entity, filing_date, section_title, content, metadata->>'fiscal_year'
                           from document_chunks where source_type='10-K' and metadata->>'chunk_mode'='structure'
                           and (metadata->>'tokens')::int >= 250 and section_title is not null""").fetchall()
    groups = defaultdict(list)
    for r in rows:
        groups[(r[2], r[6])].append(r)
    for g in groups.values():
        rng.shuffle(g)
    order = list(groups)
    qs, i, empties = [], 0, 0
    while len(qs) < n10k and empties < 200:
        g = groups[order[i % len(order)]]; i += 1
        if not g:
            empties += 1; continue
        cid, doc_id, ent, fdate, section, content, fy = g.pop()
        span = pick_span(content, rng)
        if not span:
            continue
        p = (f"You write evaluation questions for a retrieval system over bank 10-K filings.\n"
             f"Passage (from the {ENTITIES[ent]} 10-K for fiscal year {fy}, section '{section}'):\n<<<{content[:3500]}>>>\n"
             f"Key evidence: <<<{span}>>>\nWrite ONE self-contained question a financial analyst could ask that is answerable from the "
             f"key evidence, names the bank ({ENTITIES[ent]}) and the fiscal year ({fy}), and does not copy the evidence verbatim. "
             f"Also write a paraphrase with different wording and the same meaning (still naming the bank and fiscal year). "
             'Return JSON: {"question": "...", "paraphrase": "..."}')
        out = gemini_json(p)
        qs.append({"id": f"q{len(qs):02d}", "source": "10-K", "entity": ent, "fiscal_year": int(fy), "question": out["question"],
                   "paraphrase": out["paraphrase"], "must_contain": [norm_ws(span)[:160]], "doc_id": doc_id,
                   "source_chunk_id": cid, "section": section})
        print(f"  built {len(qs)}/{n10k + ncfpb}: {out['question'][:90]}", flush=True)
    comp = conn.execute("""select doc_id, entity, filing_date, metadata from document_chunks where source_type='cfpb_complaint'
                           and metadata->>'sub_issue' <> '' """).fetchall()
    rng.shuffle(comp)
    seen, per_ent = set(), defaultdict(int)
    for doc_id, ent, fdate, m in comp:
        if len(qs) >= n10k + ncfpb:
            break
        if per_ent[ent] >= (ncfpb + 2) // 3:
            continue
        key = (ent, str(fdate), m["issue"], m["state"], m["product"])
        if key in seen:
            continue
        seen.add(key); per_ent[ent] += 1
        bank = ENTITIES[ent]
        q = (f"How did {bank} respond to the complaint about '{m['issue']}' ({m['product']}) received on {fdate} from {m['state']}?")
        para = (f"For the {m['product']} complaint filed against {bank} in {m['state']} on {fdate} concerning {m['issue']}, "
                f"what was the company's response?")
        qs.append({"id": f"q{len(qs):02d}", "source": "cfpb_complaint", "entity": ent, "fiscal_year": fdate.year, "question": q,
                   "paraphrase": para, "doc_id": doc_id,
                   "must_contain": [f"received {fdate}", f"Issue: {m['issue']}", f"State: {m['state']}", f"Product: {m['product']}"]})
    GOLDEN.write_text(json.dumps(qs, indent=2), encoding="utf-8")
    print(f"wrote {len(qs)} questions to {GOLDEN}")


def load_golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def is_hit(q, chunks):
    need = [norm_ws(s) for s in q["must_contain"]]
    for c in chunks:
        if c["entity"] != q["entity"]:
            continue
        text = norm_ws(c["content"])
        if all(s in text for s in need):
            return True
    return False


# ----------------------------------------------------------------------------- phases
def phase_retrieval():
    from retrieval import retrieve
    done, golden = load_progress(), load_golden()
    retrieve("warm up the embedder", top_k=1)
    for mode in ("structure", "fixed"):
        for q in golden:
            key = f"retrieval|{mode}|{q['id']}"
            if key in done:
                continue
            ent, per = extract_entity(q["question"]), extract_period(q["question"])
            kw = {"entity": ent, "chunk_mode": mode, "top_k": 5}
            if per and re.fullmatch(r"20\d\d", per):
                kw["fiscal_year"] = int(per)
            t0 = time.perf_counter()
            chunks = retrieve(q["question"], **kw)
            ms = (time.perf_counter() - t0) * 1000
            save({"key": key, "phase": "retrieval", "config": mode, "qid": q["id"], "source": q["source"], "hit": is_hit(q, chunks),
                  "latency_ms": ms, "n": len(chunks)})
        print(f"retrieval {mode} done", flush=True)


def phase_scope_guard():
    from cache import SemanticCache
    done, golden = load_progress(), load_golden()
    if "scope|all" in done:
        return
    cache = SemanticCache()
    for q in golden:
        cache.put(q["question"], {"qid": q["id"]})
    rows, would_hit, real_hit = 0, 0, 0
    others = {e: [x for x in ENTITIES if x != e] for e in ENTITIES}
    for q in golden:
        swapped = q["question"]
        for name in (ENTITIES[q["entity"]], q["entity"]):
            swapped = re.sub(re.escape(name), ENTITIES[others[q["entity"]][0]], swapped, flags=re.I)
        if swapped == q["question"]:
            continue
        rows += 1
        vec = cache._vec(swapped)
        # similarity to the original question's own entry, ignoring scope
        orig = cache._vec(q["question"])
        if float(np.dot(vec, orig)) >= cache.threshold:
            would_hit += 1
        if cache.get(swapped, vec=vec)[0] is not None and cache.get(swapped, vec=vec)[0] != {"qid": None}:
            val, _ = cache.get(swapped, vec=vec)
            if val and val.get("qid") == q["id"]:
                real_hit += 1
    save({"key": "scope|all", "phase": "scope", "tested": rows, "sim_over_threshold_ignoring_scope": would_hit,
          "cross_entity_hits_with_scoping": real_hit})


async def phase_e2e(n):
    from agents import Pipeline
    from cache import SemanticCache
    done, golden = load_progress(), load_golden()[:n]
    cache = SemanticCache()
    pipe = await Pipeline(cache=cache).start()
    try:
        for config, use_cache in (("cache_off", False), ("cache_on", True)):
            fails = 0
            for q in golden:
                key = f"e2e|{config}|{q['id']}"
                if key in done:
                    continue
                if config == "cache_on":      # populate from the verified cache_off answer, then ask the paraphrase
                    base = done.get(f"e2e|cache_off|{q['id']}")
                    if base and base.get("verdict") == "pass" and base.get("result"):
                        cache.put(q["question"], base["result"])
                    text = q["paraphrase"]
                else:
                    text = q["question"]
                try:
                    r = await pipe.answer(text, use_cache=use_cache)
                except Exception as e:
                    fails += 1
                    print(f"  {key} ERROR {str(e)[:120]}", flush=True)
                    if fails >= 3:
                        print("3 consecutive errors; stopping (re-run to resume)"); return
                    continue
                fails = 0
                rec = {"key": key, "phase": "e2e", "config": config, "qid": q["id"], "latency_ms": r["latency_ms"],
                       "cache_hit": r["cache_hit"], "cache_similarity": r.get("cache_similarity"),
                       "verdict": (r.get("critique") or {}).get("verdict"), "attempts": (r.get("critique") or {}).get("attempts"),
                       "tokens_in": r["tokens"]["in"], "tokens_out": r["tokens"]["out"], "llm_calls": r["llm_calls"],
                       "timings_ms": r["timings_ms"], "n_citations": len(r.get("citations", [])),
                       "tool_calls": [t["tool"] for t in r.get("tool_calls", [])]}
                if config == "cache_off":
                    rec["result"] = {k: r[k] for k in ("question", "answer", "citations", "critique", "tool_calls", "chunks", "chunk_mode")}
                save(rec)
                print(f"  {key} {r['latency_ms']:.0f}ms hit={r['cache_hit']} verdict={rec['verdict']} calls={r['llm_calls']}", flush=True)
                done[key] = rec
    finally:
        await pipe.close()


# ----------------------------------------------------------------------------- report
def report():
    done = load_progress()
    recs = list(done.values())
    out, md = {}, []
    md.append("# Evaluation report\n\nEvery number below was produced by `python eval.py` on this machine "
              "(embeddings local, Neon free tier, Gemini free tier). Actual cost: **$0.00**.\n")
    golden = load_golden() if GOLDEN.exists() else []
    md.append(f"Golden set: {len(golden)} questions ({sum(q['source'] == '10-K' for q in golden)} from 10-K text/tables, "
              f"{sum(q['source'] != '10-K' for q in golden)} from CFPB complaint records), built from the ingested data.\n")

    md.append("## Retrieval: fixed-size vs structure-aware chunking\n")
    md.append("| chunking | questions | hit@5 | hit@5 (10-K) | hit@5 (CFPB) | retrieval p50 ms | p95 ms |\n|---|---|---|---|---|---|---|")
    for mode in ("structure", "fixed"):
        rs = [r for r in recs if r["phase"] == "retrieval" and r["config"] == mode]
        if not rs:
            continue
        def rate(sel):
            xs = [r["hit"] for r in rs if sel(r)]
            return f"{sum(xs)}/{len(xs)} = {sum(xs) / len(xs):.2f}" if xs else "n/a"
        lat = [r["latency_ms"] for r in rs]
        out[f"retrieval_{mode}"] = {"n": len(rs), "hit5": sum(r["hit"] for r in rs) / len(rs), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95)}
        md.append(f"| {mode} | {len(rs)} | {rate(lambda r: True)} | {rate(lambda r: r['source'] == '10-K')} | "
                  f"{rate(lambda r: r['source'] != '10-K')} | {pct(lat, 50):.0f} | {pct(lat, 95):.0f} |")
    md.append("\nCFPB records are stored once (`chunk_mode=all`), so both modes retrieve identical complaint chunks; "
              "the comparison is only meaningful on the 10-K column. Latency = in-process query embedding + pgvector SQL to Neon.\n")

    md.append("## End-to-end pipeline: cache off vs on\n")
    md.append("| config | requests | p50 ms | p95 ms | cache hits | critique pass | avg LLM calls | avg tokens in/out |\n|---|---|---|---|---|---|---|---|")
    for cfg in ("cache_off", "cache_on"):
        rs = [r for r in recs if r["phase"] == "e2e" and r["config"] == cfg]
        if not rs:
            continue
        lat = [r["latency_ms"] for r in rs]
        hits = sum(r["cache_hit"] for r in rs)
        passed = sum(r["verdict"] == "pass" for r in rs if not r["cache_hit"])
        miss = len(rs) - hits
        out[f"e2e_{cfg}"] = {"n": len(rs), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "cache_hits": hits}
        md.append(f"| {cfg} | {len(rs)} | {pct(lat, 50):.0f} | {pct(lat, 95):.0f} | {hits} | {passed}/{miss} (uncached) | "
                  f"{np.mean([r['llm_calls'] for r in rs]):.1f} | {np.mean([r['tokens_in'] for r in rs]):.0f}/{np.mean([r['tokens_out'] for r in rs]):.0f} |")
    on = [r for r in recs if r["phase"] == "e2e" and r["config"] == "cache_on"]
    if on:
        h, m = [r for r in on if r["cache_hit"]], [r for r in on if not r["cache_hit"]]
        sims = [r["cache_similarity"] for r in on if r.get("cache_similarity") is not None]
        md.append(f"\nCache-on pass asks each question's *paraphrase* after caching the original's verified answer: "
                  f"{len(h)}/{len(on)} hits (threshold 0.93)."
                  + (f" Hit latency p50 {pct([r['latency_ms'] for r in h], 50):.0f} ms; miss latency p50 {pct([r['latency_ms'] for r in m], 50):.0f} ms." if h and m else "")
                  + (f" Best same-scope similarity: median {np.median(sims):.3f}, max {max(sims):.3f}." if sims else "") + "\n")
        out["cache_on_hit_rate"] = len(h) / len(on)
    e2e = [r for r in recs if r["phase"] == "e2e" and not r["cache_hit"]]
    if e2e:
        tin, tout = sum(r["tokens_in"] for r in e2e), sum(r["tokens_out"] for r in e2e)
        md.append(f"## Cost\n\nActual spend: **$0.00** (Neon free, Gemini free tier, local embeddings). "
                  f"Measured tokens over {len(e2e)} uncached requests: {tin} in / {tout} out "
                  f"({tin / len(e2e):.0f} / {tout / len(e2e):.0f} per request).")
        pi, po = os.environ.get("LIST_PRICE_IN_PER_M"), os.environ.get("LIST_PRICE_OUT_PER_M")
        if pi and po:
            c = (tin * float(pi) + tout * float(po)) / 1e6 / len(e2e)
            md.append(f"\n*Calculation, not a charge:* at the list prices in .env (${pi}/M input, ${po}/M output) these token counts "
                      f"would cost about ${c:.5f} per request.\n")
            out["list_price_cost_per_request_usd_calculated"] = c
        else:
            md.append("\nList-price cost per request not computed (LIST_PRICE_IN_PER_M / LIST_PRICE_OUT_PER_M not set in .env).\n")
    sg = done.get("scope|all")
    if sg:
        md.append("## Cache scoping check (no LLM)\n")
        md.append(f"{sg['tested']} golden questions were re-asked with the bank swapped for another. "
                  f"{sg['sim_over_threshold_ignoring_scope']} of them had cosine >= 0.93 to the original (would be false hits without scoping); "
                  f"cross-entity hits actually served: **{sg['cross_entity_hits_with_scoping']}**.\n")
        out["scope_guard"] = sg
    (ROOT / "EVAL_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "eval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-golden", "retrieval", "e2e", "scope-guard", "report"])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "build-golden":
        build_golden()
    elif a.cmd == "retrieval":
        phase_retrieval()
    elif a.cmd == "scope-guard":
        phase_scope_guard()
    elif a.cmd == "e2e":
        from telemetry import setup_tracing
        setup_tracing()
        asyncio.run(phase_e2e(a.n))
    else:
        report()


if __name__ == "__main__":
    main()
