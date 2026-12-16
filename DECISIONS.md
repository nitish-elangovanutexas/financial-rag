# Decisions

Defaults chosen without asking, as requested. Measured results live in `EVAL_REPORT.md`, not here. The sections below describe the original plan; the last section records what changed.

## Budget
- $0. Only free tiers: Neon free Postgres, Gemini API free tier, local fastembed, EDGAR/CFPB public downloads. No billing, no payment method.

## Environment
- Python 3.12.10 installed with winget (the machine only had 3.13); venv in `.venv/`.
- **ADK and CrewAI install and import together** (google-adk 2.16.1, crewai 1.15.52, `pip check` clean), so the full ADK + CrewAI design is used. No ADK-only fallback was needed.
- Docker is not installed on this machine, so the `Dockerfile` has **not been built or run**.

## LLM
- Model: `gemini-3.5-flash`, kept in `.env` as `GEMINI_MODEL`. Chosen by calling the key's model list and test-generating: `gemini-3.8-flash` returned 503 (demand), `gemini-2.5-flash` returns 404 "no longer available to new users".
- Gemini is used for text generation only (analysis, critique, golden-question writing). Embeddings are local.
- A process-wide rate limiter (`LLM_RPM`, default 8 requests/minute) plus ADK retry options (429/500/503 backoff) protect the free-tier quota.

## Data
- **CFPB narratives are not available.** The public CFPB search API and the bulk `complaints.csv.zip` no longer include the consumer narrative field (checked both). Complaints are therefore ingested as structured records (product, sub-product, issue, sub-issue, state, company responses, date, id) rendered as one short text chunk each. Retrieval over them is lower-signal than over narratives would be; this is a data limitation, not a pipeline choice.
- 2,000 complaints, split evenly across JPM / BAC / WFC, random sample (seed 7) of complaints received since 2025-01-01, from the bulk CSV (the API is rate-limited and has no narratives anyway). Company-name mapping: JPMORGAN CHASE & CO. -> JPM, BANK OF AMERICA, NATIONAL ASSOCIATION -> BAC, WELLS FARGO & COMPANY -> WFC.
- 10-Ks: latest 2 per company from EDGAR. If the primary document is a small wrapper and a much larger non-exhibit `.htm` exists in the filing (Wells Fargo's annual report is exhibit 13 style), both are ingested.
- `entity` is the ticker (JPM/BAC/WFC) for both sources so questions can span them.
- Storage guard: ingestion stops if `pg_database_size` exceeds `MAX_DB_MB` (default 400 of Neon's 512 MB).

## Chunking
- Structure-aware: sections (Item headings) never merge; chunks target 400-510 tokens. **Upper bound is 510, not 600**, because bge-base truncates input at 512 tokens, so anything longer would silently lose its tail in the embedding. Chunks are smaller than 400 only at a section end.
- Tables are atomic units kept with their lead-in line (caption/header text); oversized tables are split by rows with lead-in and header row repeated in every piece.
- Fixed mode: 500-token windows, 50 overlap, ignoring structure, over the same extracted text.
- Token counts use the real bge tokenizer (truncation disabled for counting), not an estimate.
- fastembed maps `BAAI/bge-base-en-v1.5` to its ONNX build (`Qdrant/bge-base-en-v1.5-onnx-Q`, as printed by the cache path at download); this is what actually runs.
- Both 10-K chunkings are stored in the same table, distinguished by `metadata.chunk_mode` (`structure` | `fixed`). Complaints are stored once with `chunk_mode=all` and are eligible in both modes.
- Resume: deterministic `chunk_id = doc_id:mode:index`, `ON CONFLICT DO NOTHING`, and only chunks not yet in the DB are embedded.

## Agents
- ADK `Orchestrator` (custom `BaseAgent`) runs Retrieval -> Analysis -> Critique, max 1 retry (2 analysis attempts total).
- Retrieval is an ADK agent with **no LLM**: entity/period come from rule-based extraction (`scope.py`) or explicit filters, and it calls the MCP tool `retrieve_chunks`. Saves free-tier requests.
- Analysis is an ADK `LlmAgent` whose only tool is the MCP `calculate_metric` (via `McpToolset`); it must cite `chunk_id`s.
- Critique is a CrewAI agent, run after a deterministic check (answer non-empty, every cited chunk_id was actually retrieved, citations present unless the answer says evidence is insufficient). Deterministic failures skip the LLM call.
- After the retry, the last answer is returned with its critique verdict (`fail` is visible in the response) rather than withheld.

## Cache
- In-memory (per process). Hit requires cosine >= 0.93 **and** identical `(entity, period, filters)` scope; entity/period extracted by regex, explicit filters override. Ambiguous (multi-bank) questions get entity `None`.
- Only answers whose critique verdict is `pass` are cached.
- Not persisted across restarts (keeps Neon storage for chunks).

## Eval
- Golden set: 30 questions generated from the ingested data (20 from 10-K passages, 10 from complaint records), seed 11, in `golden.json`. 10-K questions are written by Gemini from a passage plus a programmatically chosen evidence sentence/table row; complaint questions are templated.
- **hit@5** is chunking-independent: a hit is any of the top 5 chunks (right entity) whose text contains the evidence string(s). A fixed-size window that splits the evidence across two chunks counts as a miss.
- Latency percentiles are numpy linear percentiles over measured runs. Retrieval latency is in-process (embedding + SQL to Neon); end-to-end latency includes rate-limiter waits.
- Cache-on pass asks each question's paraphrase after caching the original's verified answer, so the hit rate reflects real paraphrase similarity, not exact repeats.
- Cost: actual spend is $0. Any per-request list-price figure is a calculation from measured token counts and prices set in `.env`; it is labelled as such in the report.

## Demo night (2026-12-16): these override anything above
- Load cut to a demo sample for a weak laptop: 300 complaints (subsampled from the saved 2,000), 150 contiguous structure-aware chunks each for BAC and WFC (from where the results discussion starts), JPM in full. 2 CPU threads, small embedding batches.
- Database connections use autocommit (fixes the idle-in-transaction crash).
- `mcp_server.py` loads the embedding model before serving (first run hung on Windows without this). The calculator-only instance skips it.
- CrewAI telemetry and tracing disabled.
- New `eval_demo.py` (10 hand-written questions) replaces `eval.py` for reported numbers; `eval.py` has not been run.
- Chunking comparison: JPM only, retrieval only, hit judged on the text of the top 5 chunks; 3 questions from the eval plus 5 extra lookups written before running it.
- Cache scope now also includes metric words, years, dates, state codes and change wording, because 0.93 cosine alone matched different questions.
- After the daily quota ran out, the unfinished eval questions were queued for after the reset on the same model, so results are not mixed across models. `gemini-3.5-flash-lite` is the demo backup only.
- `.env.example`: personal contact string replaced with a placeholder.
- Search reconnects once if Neon has dropped the idle connection.
- Not fixed: the Neon URL goes through a transaction pooler, so the session settings for HNSW in `retrieval.py` may not persist between queries.
- q06 retrieval miss is left as scored (percent sign mismatch, explained in the report).
