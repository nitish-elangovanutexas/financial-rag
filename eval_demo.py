"""10-question end-to-end eval on the demo sample.

    python eval_demo.py          # run (resumes; finished questions are skipped), then write the report
    python eval_demo.py report   # only rebuild EVAL_REPORT.md from data/eval_demo.jsonl

Questions and expected values are hand-written from the loaded chunks. Scoring:
  retrieval hit  - a retrieved chunk holds the evidence (10-K: right bank + evidence text; CFPB: the exact record)
  answer correct - the expected value appears in the answer
  critic pass    - citation check + CrewAI critique
"""
import asyncio
import json
import re
import statistics
import sys
import time

from common import DATA, ROOT, get_conn, norm_ws

OUT = DATA / "eval_demo.jsonl"


def k(qid, entity, question, expect, evidence=None, doc_id=None):
    return {"id": qid, "entity": entity, "question": question, "expect": expect, "evidence": evidence, "doc_id": doc_id}


QUESTIONS = [
    k("q01", "JPM", "What was JPMorgan Chase's net income in fiscal year 2025?", r"57,048|57\.0\d* billion", ["57,048"]),
    k("q02", "JPM", "What were JPMorgan Chase's total assets at the end of fiscal year 2025?", r"4,424,900|4\.4\d* trillion", ["4,424,900"]),
    k("q03", "JPM", "What was the percent change in JPMorgan Chase's total net revenue from 2024 to 2025?", r"2\.7[56]|2\.8 ?%", ["182,447", "177,556"]),
    k("q04", "BAC", "What was Bank of America's net income in fiscal year 2025?", r"30,509|30\.5\d* billion", ["30,509"]),
    k("q05", "BAC", "What was the percent change in Bank of America's net income from 2024 to 2025?", r"13\.1", ["30,509", "26,973"]),
    k("q06", "WFC", "What was Wells Fargo's Common Equity Tier 1 (CET1) ratio under the Standardized Approach in 2025?", r"10\.6", ["10.61%"]),
    k("q07", "WFC", "What were Wells Fargo's total deposits at December 31, 2025?", r"1,426,207|1\.4\d* trillion", ["1,426,207"]),
    k("q08", "BAC", "How did Bank of America respond to the credit card complaint about advertising and marketing received from AZ on 2025-01-17?",
      r"(?<!non-)monetary relief", doc_id="cfpb-11662452"),
    k("q09", "WFC", "How did Wells Fargo respond to the money transfer fraud or scam complaint received from CA on 2025-01-04?",
      r"(?<!non-)monetary relief", doc_id="cfpb-11383015"),
    k("q10", "JPM", "How did JPMorgan Chase respond to the complaint about improper use of a credit report received from OH on 2025-01-08?",
      r"non-monetary relief", doc_id="cfpb-11428265"),
]


def load():
    if not OUT.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip())}


def is_evidence(q, row):
    """row = (chunk_id, doc_id, entity, content)"""
    if q["doc_id"]:
        return row[1] == q["doc_id"]
    return row[2] == q["entity"] and all(s in norm_ws(row[3]) for s in q["evidence"])


async def run():
    from telemetry import setup_tracing

    setup_tracing()
    from agents import Pipeline
    from cache import SemanticCache

    done, cache = load(), SemanticCache()
    pipe = await Pipeline(cache=cache).start()
    try:
        fails = 0
        for q in QUESTIONS:
            if q["id"] in done:
                continue
            try:
                r = await asyncio.wait_for(pipe.answer(q["question"]), 420)
            except Exception as e:
                print(q["id"], "ERROR", str(e)[:200].replace("\n", " "), flush=True)
                fails += 1
                if fails >= 3:
                    print("3 errors in a row; stopping (re-run to resume)")
                    break
                continue
            fails = 0
            ids = [c["chunk_id"] for c in r["chunks"]]
            rows = get_conn().execute(   # fresh connection: Neon drops idle ones
                "select chunk_id, doc_id, entity, content from document_chunks where chunk_id = any(%s)", (ids,)).fetchall()
            evid = {row[0] for row in rows if is_evidence(q, row)}
            verdict = r["critique"]["verdict"]
            rec = {"id": q["id"], "entity": q["entity"], "source": "CFPB" if q["doc_id"] else "10-K", "question": q["question"],
                   "answer": r["answer"], "retrieval_hit": bool(evid), "cited_evidence": bool(evid & set(r["citations"])),
                   "correct": bool(re.search(q["expect"], r["answer"], re.I)), "verdict": verdict,
                   "attempts": r["critique"]["attempts"], "issues": r["critique"]["issues"], "latency_s": r["latency_ms"] / 1000,
                   "llm_calls": r["llm_calls"], "tokens_in": r["tokens"]["in"], "tokens_out": r["tokens"]["out"],
                   "calculator": any(t["tool"] == "calculate_metric" for t in r["tool_calls"])}
            if verdict == "pass":     # repeat the same question: should be served from the semantic cache
                t0 = time.perf_counter()
                again = await pipe.answer(q["question"])
                rec["repeat_cache_hit"], rec["repeat_s"] = again["cache_hit"], time.perf_counter() - t0
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(q["id"], f"hit={rec['retrieval_hit']} correct={rec['correct']} {verdict} {rec['latency_s']:.0f}s", flush=True)
    finally:
        await pipe.close()


def chunking_section():
    path = DATA / "chunking_eval.json"
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    md = ["", "## Chunking comparison (JPM 10-K, retrieval only, no Gemini calls)", "",
          "Hit@5 = the text of the top 5 chunks contains the answer. Produced by `python eval_chunking.py`.", "",
          "| question set | structure-aware | fixed-size |", "|---|---|---|"]
    for group, label in (("main", "JPM questions from the end-to-end eval"), ("extra", "extra JPM lookups"), (None, "all")):
        rs = [r for r in d["retrieval"] if group in (None, r["group"])]
        md.append(f"| {label} | {sum(r['structure'] for r in rs)}/{len(rs)} | {sum(r['fixed'] for r in rs)}/{len(rs)} |")
    md += ["", "| id | question | structure-aware | fixed-size |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {r['question']} | {'hit' if r['structure'] else 'miss'} | {'hit' if r['fixed'] else 'miss'} |"
           for r in d["retrieval"]]
    md += ["", "Too few questions to call a winner reliably. Expected values were taken from the loaded structure-aware "
           "chunks and checked as exact text.", "",
           "### Chunk size vs the embedding model's 512-token limit", "",
           "Token counts include the 2 special tokens.", "",
           "| source | bank | chunking | chunks | median | max | over limit |", "|---|---|---|---|---|---|---|"]
    md += [f"| {t['source']} | {t['entity']} | {t['mode']} | {t['chunks']} | {t['median']:.0f} | {t['max']} | {t['over_limit']} |"
           for t in d["tokens"]]
    md += ["", "### Semantic cache: different questions, same bank and year", "",
           "Embedding similarity alone is above the 0.93 threshold for different questions, so a guard was added (scope.py): the "
           "metric, years, dates, state codes and change wording must match too. It only knows a fixed list of metrics.", "",
           "| question A | question B | cosine | wrong answer served, before guard | after guard |", "|---|---|---|---|---|"]
    md += [f"| {c['a']} | {c['b']} | {c['similarity']:.3f} | {'YES' if c['false_hit_before'] else 'no'} | {'**YES**' if c['false_hit'] else 'no'} |" for c in d["cache"]]
    return md


def report():
    done = load()
    rs = [done[q["id"]] for q in QUESTIONS if q["id"] in done]
    counts = get_conn().execute(
        "select source_type, entity, metadata->>'chunk_mode', count(*), pg_database_size(current_database()) "
        "from document_chunks group by 1,2,3 order by 1,2,3").fetchall()
    n = len(rs)

    def tally(key, sel=lambda r: True):
        xs = [r[key] for r in rs if sel(r)]
        return f"{sum(xs)}/{len(xs)}"

    md = ["# Evaluation report", "",
          f"Produced by `python eval_demo.py` on {time.strftime('%Y-%m-%d')}. Demo-sized data and only {len(QUESTIONS)} "
          "questions, so treat the scores as a smoke test, not a benchmark.", "",
          "## Loaded data", "", "| source | bank | chunking | chunks |", "|---|---|---|---|"]
    md += [f"| {s} | {e} | {m} | {c} |" for s, e, m, c, _ in counts]
    md += ["", f"Total {sum(c[3] for c in counts)} chunks; database {counts[0][4] / 1e6:.0f} MB.", "",
           "- JPM has the full latest 10-K (structure-aware). BAC and WFC have a contiguous 150-chunk slice of the latest 10-K only.",
           "- CFPB: 300 complaints, 100 per bank, sampled from complaints received since 2025-01-01. Structured fields only, no narratives.",
           "- Fixed-size chunks exist for JPM only and are used only by the chunking comparison below.", ""]
    if not n:
        md.append("No questions completed.")
    else:
        lat = [r["latency_s"] for r in rs]
        missing = [q["id"] for q in QUESTIONS if q["id"] not in done]
        md += ["## End-to-end results", "", f"Completed: **{n}/{len(QUESTIONS)}** questions." + (
               f" Not completed: {', '.join(missing)} (Gemini free-tier quota, HTTP 429: 20 requests per day per model). "
               "They are not counted as right or wrong." if missing else ""), "", "| measure | all | 10-K | CFPB |", "|---|---|---|---|"]
        for label, key in (("retrieval hit (top 5)", "retrieval_hit"), ("answer correct", "correct"),
                           ("cited the evidence chunk", "cited_evidence")):
            md.append(f"| {label} | {tally(key)} | {tally(key, lambda r: r['source'] == '10-K')} | {tally(key, lambda r: r['source'] == 'CFPB')} |")
        passed = [r for r in rs if r["verdict"] == "pass"]
        md += [f"| critic passed | {len(passed)}/{n} | | |", "",
               f"- Latency per uncached question: median {statistics.median(lat):.0f} s, min {min(lat):.0f} s, max {max(lat):.0f} s "
               "(includes the rate limiter and any Gemini retries).",
               f"- LLM calls: {sum(r['llm_calls'] for r in rs)} total. Tokens: {sum(r['tokens_in'] for r in rs)} in, "
               f"{sum(r['tokens_out'] for r in rs)} out. Spend: $0 (free tiers).",
               f"- Calculator tool used on {sum(r['calculator'] for r in rs)} questions.",
               f"- Retried after a critic rejection: {sum(r['attempts'] > 1 for r in rs)}."]
        if passed:
            md.append(f"- Semantic cache: {sum(r['repeat_cache_hit'] for r in passed)}/{len(passed)} identical repeats served from "
                      f"cache (median {statistics.median(r['repeat_s'] for r in passed):.2f} s). Paraphrases were not tested.")
        md += ["", "## Per question", "", "| id | question | hit | correct | critic | s |", "|---|---|---|---|---|---|"]
        md += [f"| {r['id']} | {r['question']} | {'yes' if r['retrieval_hit'] else 'NO'} | {'yes' if r['correct'] else 'NO'} | "
               f"{r['verdict']} | {r['latency_s']:.0f} |" for r in rs]
        bad = [r for r in rs if not r["correct"] or r["verdict"] != "pass"]
        if bad:
            md += ["", "## Failures"]
            for r in bad:
                md += ["", f"**{r['id']}** answer: {norm_ws(r['answer'])[:300]}", f"Critic: {'; '.join(r['issues'])[:300] or 'passed'}"]
    md += ["", "## How to read these numbers", "",
           "- \"Answer correct\" means the expected value appears in the answer (a text match, not a human review).",
           "- The questions were written by the AI assistant that built the project, from the loaded chunks, so they favour "
           "questions the data can answer.",
           "- Retrieval hit is strict text matching. q06 is scored a miss because it looks for `10.61%`; the answer cites a table "
           "chunk that shows the same figure without the percent sign. The score is left as measured.",
           "- The run was split across two sessions by the daily quota (q01-q05 and q07 first, the rest after the reset), same model.",
           "- Latency was measured on a laptop with free-tier services; it varies a lot with Gemini load."]
    md += chunking_section()
    (ROOT / "EVAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if "report" not in sys.argv:
        asyncio.run(run())
    report()
