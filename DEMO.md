# Demo

All commands are PowerShell. You need two windows.

## Before presenting

Gemini's free tier allows **20 requests per model per day** (reset at midnight Pacific). One uncached question uses
2 to 4 requests. Building and testing already used about half of the allowance that resets at 2:00 am Central on
December 17, so until then expect only a few uncached questions on the default model. Don't spend them rehearsing: ask the demo question once, leave the server running, and the repeat
is served from the cache.

## 1. Start the app (window 1)

```powershell
cd C:\Users\eniti\OneDrive\Desktop\financial-rag
$env:OMP_NUM_THREADS = "2"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete`. Stop it later with Ctrl+C.

## 2. Ask the question (window 2)

This question passed the eval (q01).

```powershell
$body = @{ question = "What was JPMorgan Chase's net income in fiscal year 2025?" } | ConvertTo-Json
$r = Invoke-RestMethod -Uri http://127.0.0.1:8000/query -Method Post -ContentType "application/json" -Body $body
$r.answer
$r.citations
$r.critique.verdict
"cache_hit=$($r.cache_hit)  llm_calls=$($r.llm_calls)  latency_ms=$([int]$r.latency_ms)"
```

Expected: $57,048 million, a cited chunk id, `pass`, `cache_hit=False`.

## 3. Show the cache hit

Run the same block again. Expect `cache_hit=True  llm_calls=0` and a latency well under a second.
The cache lives in memory, so restarting the server empties it.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

`cache_hits` goes up by one for each repeat.

## If Gemini is rate-limited

The app shows `Internal Server Error` (HTTP 500) after about a minute of retries, and window 1 shows
`429 RESOURCE_EXHAUSTED`. In order of preference:

**A. Switch to the backup model** (its own daily quota; tested on this question). In window 1 press Ctrl+C, then:

```powershell
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The eval scores in `EVAL_REPORT.md` were measured on `gemini-3.5-flash`, not on this model.
To go back: `Remove-Item Env:GEMINI_MODEL`, or open a new window.

**B. Show retrieval only** (no Gemini at all, works with the server stopped):

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -c "from retrieval import retrieve; [print(c['chunk_id'], c['score'], c['content'][:300], sep='\n') for c in retrieve('JPMorgan Chase net income 2025', entity='JPM', top_k=3)]"
```

**C. Show saved results:** open `EVAL_REPORT.md`.

## Other things that can go wrong

- First request is slow: the embedding model loads at startup and Neon wakes from idle. Ask once before presenting.
- Port already in use: replace `8000` with `8001` in both windows.
