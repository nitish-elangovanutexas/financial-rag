# Financial RAG (multi-agent)

Question answering over bank **10-K filings** and **CFPB complaint records** (JPMorgan, Bank of America, Wells Fargo),
with a Google ADK orchestrator, MCP tools, a CrewAI critic, a scoped semantic cache and OpenTelemetry spans.
Free tiers only: Neon Postgres + pgvector, local embeddings, Gemini. Cost: $0.

```
POST /query -> cache lookup -> ADK orchestrator
                                 |- retrieval agent --MCP--> retrieve_chunks (pgvector + filters)
                                 |- analysis agent (Gemini) --MCP--> calculate_metric; cites chunk_ids
                                 '- critique (code check, then CrewAI + Gemini); one retry on failure
```

## What is loaded

A **demo sample**, not the full corpus: JPM's latest 10-K in full (both chunkings), a 150-chunk slice of the latest
BAC and WFC 10-Ks, and 300 complaints (structured fields, no narratives).

## Run

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # fill in DATABASE_URL, GEMINI_API_KEY, SEC_USER_AGENT
```

Load the demo sample (resumable; CPU-bound):

```powershell
.venv\Scripts\python ingest.py --complaints 300 --skip-filings
.venv\Scripts\python ingest.py --skip-complaints --tickers JPM --filings 1
.venv\Scripts\python ingest.py --skip-complaints --tickers BAC,WFC --filings 1 --modes structure --max-chunks 150
```

Start the app and ask a question: see [DEMO.md](DEMO.md).

Tests and evaluation:

```powershell
.venv\Scripts\python -m pytest -q tests     # chunking, calculator, cache scoping
.venv\Scripts\python eval_demo.py           # 10 questions end to end (uses Gemini quota; resumes)
.venv\Scripts\python eval_chunking.py       # fixed vs structure-aware, retrieval only
.venv\Scripts\python eval_demo.py report    # rebuild EVAL_REPORT.md
```

`eval_demo.py` keeps finished answers in `data/eval_demo.jsonl` and skips them; rename that file for a fresh run.

## Settings (`.env`)

`DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.5-flash`; `gemini-3.5-flash-lite` also tested on one
question), `SEC_USER_AGENT`; optional `LLM_RPM` (default 8), `EMBED_THREADS` (default 2), `MAX_DB_MB` (default 400).

## Files

| file | purpose |
|---|---|
| `ingest.py`, `chunking.py`, `db/schema.sql` | download, chunk, embed, store |
| `retrieval.py`, `metrics.py`, `mcp_server.py` | search and calculator, exposed over MCP |
| `agents.py` | orchestrator, retrieval and analysis agents, CrewAI critic |
| `cache.py`, `scope.py` | semantic cache and its scoping rules |
| `app.py`, `telemetry.py` | FastAPI `/query` and `/health`; spans in `data/traces.jsonl` |
| `EVAL_REPORT.md` | measured results |
| `DEMO.md`, `INTERVIEW.md`, `DECISIONS.md` | demo steps, talking points, choices made |

## Not run or not done

- `eval.py` (the original 30-question harness) has never been run; use `eval_demo.py`.
- The `Dockerfile` has never been built (Docker is not installed here).
- A full load (2,000 complaints, two 10-Ks per bank) has not been done.

## Known limitations

- Free-tier Gemini allows 20 requests per model per day; when exhausted, `/query` returns HTTP 500.
- The cache is in memory, and its guard against look-alike questions covers a fixed list of metrics.
- Most BAC and WFC content is not loaded.
