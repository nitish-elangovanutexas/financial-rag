# Evaluation report

Produced by `python eval_demo.py` on 2026-12-16. Demo-sized data and only 10 questions, so treat the scores as a smoke test, not a benchmark.

## Loaded data

| source | bank | chunking | chunks |
|---|---|---|---|
| 10-K | BAC | structure | 150 |
| 10-K | JPM | fixed | 601 |
| 10-K | JPM | structure | 668 |
| 10-K | WFC | structure | 150 |
| cfpb_complaint | BAC | all | 100 |
| cfpb_complaint | JPM | all | 100 |
| cfpb_complaint | WFC | all | 100 |

Total 1869 chunks; database 27 MB.

- JPM has the full latest 10-K (structure-aware). BAC and WFC have a contiguous 150-chunk slice of the latest 10-K only.
- CFPB: 300 complaints, 100 per bank, sampled from complaints received since 2025-01-01. Structured fields only, no narratives.
- Fixed-size chunks exist for JPM only and are used only by the chunking comparison below.

## End-to-end results

Completed: **10/10** questions.

| measure | all | 10-K | CFPB |
|---|---|---|---|
| retrieval hit (top 5) | 9/10 | 6/7 | 3/3 |
| answer correct | 10/10 | 7/7 | 3/3 |
| cited the evidence chunk | 9/10 | 6/7 | 3/3 |
| critic passed | 10/10 | | |

- Latency per uncached question: median 59 s, min 20 s, max 263 s (includes the rate limiter and any Gemini retries).
- LLM calls: 24 total. Tokens: 58526 in, 17457 out. Spend: $0 (free tiers).
- Calculator tool used on 3 questions.
- Retried after a critic rejection: 0.
- Semantic cache: 10/10 identical repeats served from cache (median 0.08 s). Paraphrases were not tested.

## Per question

| id | question | hit | correct | critic | s |
|---|---|---|---|---|---|
| q01 | What was JPMorgan Chase's net income in fiscal year 2025? | yes | yes | pass | 22 |
| q02 | What were JPMorgan Chase's total assets at the end of fiscal year 2025? | yes | yes | pass | 20 |
| q03 | What was the percent change in JPMorgan Chase's total net revenue from 2024 to 2025? | yes | yes | pass | 30 |
| q04 | What was Bank of America's net income in fiscal year 2025? | yes | yes | pass | 223 |
| q05 | What was the percent change in Bank of America's net income from 2024 to 2025? | yes | yes | pass | 110 |
| q06 | What was Wells Fargo's Common Equity Tier 1 (CET1) ratio under the Standardized Approach in 2025? | NO | yes | pass | 263 |
| q07 | What were Wells Fargo's total deposits at December 31, 2025? | yes | yes | pass | 104 |
| q08 | How did Bank of America respond to the credit card complaint about advertising and marketing received from AZ on 2025-01-17? | yes | yes | pass | 26 |
| q09 | How did Wells Fargo respond to the money transfer fraud or scam complaint received from CA on 2025-01-04? | yes | yes | pass | 50 |
| q10 | How did JPMorgan Chase respond to the complaint about improper use of a credit report received from OH on 2025-01-08? | yes | yes | pass | 68 |

## How to read these numbers

- "Answer correct" means the expected value appears in the answer (a text match, not a human review).
- The questions were written by the AI assistant that built the project, from the loaded chunks, so they favour questions the data can answer.
- Retrieval hit is strict text matching. q06 is scored a miss because it looks for `10.61%`; the answer cites a table chunk that shows the same figure without the percent sign. The score is left as measured.
- The run was split across two sessions by the daily quota (q01-q05 and q07 first, the rest after the reset), same model.
- Latency was measured on a laptop with free-tier services; it varies a lot with Gemini load.

## Chunking comparison (JPM 10-K, retrieval only, no Gemini calls)

Hit@5 = the text of the top 5 chunks contains the answer. Produced by `python eval_chunking.py`.

| question set | structure-aware | fixed-size |
|---|---|---|
| JPM questions from the end-to-end eval | 3/3 | 2/3 |
| extra JPM lookups | 3/5 | 2/5 |
| all | 6/8 | 4/8 |

| id | question | structure-aware | fixed-size |
|---|---|---|---|
| q01 | What was JPMorgan Chase's net income in fiscal year 2025? | hit | miss |
| q02 | What were JPMorgan Chase's total assets at the end of fiscal year 2025? | hit | hit |
| q03 | What was the percent change in JPMorgan Chase's total net revenue from 2024 to 2025? | hit | hit |
| x1 | What was JPMorgan Chase's total noninterest expense in fiscal year 2025? | hit | miss |
| x2 | What was JPMorgan Chase's provision for credit losses in fiscal year 2025? | miss | miss |
| x3 | What were JPMorgan Chase's total deposits at the end of fiscal year 2025? | miss | hit |
| x4 | How many employees did JPMorgan Chase have at the end of fiscal year 2025? | hit | miss |
| x5 | What was JPMorgan Chase's net interest income in fiscal year 2025? | hit | hit |

Too few questions to call a winner reliably. Expected values were taken from the loaded structure-aware chunks and checked as exact text.

### Chunk size vs the embedding model's 512-token limit

Token counts include the 2 special tokens.

| source | bank | chunking | chunks | median | max | over limit |
|---|---|---|---|---|---|---|
| 10-K | BAC | structure | 150 | 448 | 512 | 0 |
| 10-K | JPM | fixed | 601 | 502 | 504 | 0 |
| 10-K | JPM | structure | 668 | 456 | 512 | 0 |
| 10-K | WFC | structure | 150 | 452 | 512 | 0 |
| cfpb_complaint | BAC | all | 100 | 109 | 138 | 0 |
| cfpb_complaint | JPM | all | 100 | 89 | 108 | 0 |
| cfpb_complaint | WFC | all | 100 | 110 | 129 | 0 |

### Semantic cache: different questions, same bank and year

Embedding similarity alone is above the 0.93 threshold for different questions, so a guard was added (scope.py): the metric, years, dates, state codes and change wording must match too. It only knows a fixed list of metrics.

| question A | question B | cosine | wrong answer served, before guard | after guard |
|---|---|---|---|---|
| What was JPMorgan Chase's net income in fiscal year 2025? | What was JPMorgan Chase's net interest income in fiscal year 2025? | 0.971 | YES | no |
| What was JPMorgan Chase's net income in fiscal year 2025? | What was JPMorgan Chase's total net revenue in fiscal year 2025? | 0.957 | YES | no |
| What were JPMorgan Chase's total assets at the end of fiscal year 2025? | What were JPMorgan Chase's total deposits at the end of fiscal year 2025? | 0.921 | no | no |
