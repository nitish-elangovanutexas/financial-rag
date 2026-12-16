"""Ingest CFPB complaints and SEC 10-Ks into Neon (pgvector).

Resumable: chunk_ids are deterministic and inserted with ON CONFLICT DO NOTHING; on
restart only chunks missing from the DB are embedded. Cached downloads live in data/.

    python ingest.py                      # everything
    python ingest.py --skip-filings       # complaints only
    python ingest.py --complaints 2000 --filings 2 --modes structure,fixed
"""
import argparse
import csv
import io
import json
import random
import re
import sys
import time
import zipfile
from datetime import date, datetime

import httpx
from bs4 import BeautifulSoup, Tag
from psycopg.types.json import Jsonb

from chunking import Block, blocks_to_text, fixed_chunks, structure_chunks
from common import (DATA, ENTITIES, ROOT, count_tokens, embed_passages, get_conn, norm_ws, token_offsets)

import os

SEC_UA = os.environ.get("SEC_USER_AGENT", "financial-rag contact@example.com")
CIKS = {"JPM": "0000019617", "BAC": "0000070858", "WFC": "0000072971"}
CFPB_COMPANY = {
    "JPMORGAN CHASE & CO.": "JPM",
    "BANK OF AMERICA, NATIONAL ASSOCIATION": "BAC",
    "WELLS FARGO & COMPANY": "WFC",
}
CFPB_ZIP_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
MAX_DB_MB = int(os.environ.get("MAX_DB_MB", "400"))   # Neon free plan = 512 MB; keep headroom
BOLD_RE = re.compile(r"font-weight:\s*(bold|[6-9]00)", re.I)
NOISE_RE = re.compile(r"^(\d{1,4}|table of contents|index|page \d+.*)$", re.I)


# ----------------------------------------------------------------------------- db helpers
def db_size_mb(conn) -> float:
    return conn.execute("select pg_database_size(current_database())").fetchone()[0] / 1e6


def init_schema(conn):
    conn.execute((ROOT / "db" / "schema.sql").read_text())
    conn.commit()


def existing_chunk_ids(conn, doc_ids):
    rows = conn.execute("select chunk_id from document_chunks where doc_id = any(%s)", (list(doc_ids),)).fetchall()
    return {r[0] for r in rows}


def insert_rows(conn, rows):
    with conn.cursor() as cur:
        cur.executemany(
            """insert into document_chunks
               (chunk_id, doc_id, source_type, entity, filing_date, section_title, chunk_index, content, metadata, embedding)
               values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) on conflict (chunk_id) do nothing""",
            rows,
        )
    conn.commit()


def store_chunks(conn, doc_id, source_type, entity, filing_date, mode, chunks, extra_meta, batch=16):
    """Embed + insert chunks not already stored. Returns (new, total)."""
    have = existing_chunk_ids(conn, [doc_id])
    todo = []
    for i, ch in chunks:
        cid = f"{doc_id}:{mode}:{i}"
        if cid not in have:
            todo.append((i, cid, ch))
    for s in range(0, len(todo), batch):
        part = todo[s : s + batch]
        vecs = embed_passages([c.content for _, _, c in part])
        rows = []
        for (i, cid, ch), v in zip(part, vecs):
            meta = {**extra_meta, "chunk_mode": mode, "tokens": ch.tokens}
            rows.append((cid, doc_id, source_type, entity, filing_date, ch.section_title or None, i, ch.content, Jsonb(meta), v))
        insert_rows(conn, rows)
        print(f"    {min(s + batch, len(todo))}/{len(todo)}", flush=True)
    return len(todo), len(chunks)


# ----------------------------------------------------------------------------- CFPB
def build_complaint_sample(n_total, since="2025-01-01", seed=7):
    """Stream the CFPB bulk CSV; keep complaints for our 3 banks since `since`; sample n_total.
    The public CSV/API no longer carries consumer narratives, so records are the structured fields only."""
    cache = DATA / f"cfpb_sample_{n_total}.jsonl"
    if cache.exists() and cache.stat().st_size > 0:
        return [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines()]
    bigger = DATA / "cfpb_sample_2000.jsonl"
    if n_total < 2000 and bigger.exists() and bigger.stat().st_size > 0:   # subsample, no CSV re-scan
        rows = [json.loads(l) for l in bigger.read_text(encoding="utf-8").splitlines()]
        out = []
        for i, t in enumerate(sorted(CFPB_COMPANY.values())):
            pool = [r for r in rows if r["entity"] == t]
            k = n_total // 3 + (1 if i < n_total % 3 else 0)
            out.extend(random.Random(seed).sample(pool, min(k, len(pool))))
        cache.write_text("\n".join(json.dumps(r) for r in out), encoding="utf-8")
        return out
    zpath = DATA / "raw" / "complaints.csv.zip"
    if not zpath.exists():
        zpath.parent.mkdir(exist_ok=True)
        print("downloading CFPB bulk CSV ...")
        with httpx.stream("GET", CFPB_ZIP_URL, headers={"User-Agent": SEC_UA}, follow_redirects=True, timeout=None) as r, open(zpath, "wb") as f:
            for b in r.iter_bytes(1 << 20):
                f.write(b)
    csv.field_size_limit(1 << 24)
    pools = {t: [] for t in CFPB_COMPANY.values()}
    with zipfile.ZipFile(zpath) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", newline="")):
                t = CFPB_COMPANY.get(row.get("Company"))
                if not t:
                    continue
                d = row["Date received"]
                iso = d if "-" in d else datetime.strptime(d, "%m/%d/%Y").date().isoformat()
                if iso < since:
                    continue
                pools[t].append({
                    "complaint_id": row["Complaint ID"], "entity": t, "date": iso, "product": row["Product"],
                    "sub_product": row["Sub-product"], "issue": row["Issue"], "sub_issue": row["Sub-issue"],
                    "state": row["State"], "company_response": row["Company response to consumer"],
                    "public_response": row["Company public response"], "timely": row["Timely response?"],
                    "submitted_via": row["Submitted via"], "tags": row["Tags"],
                })
    rng = random.Random(seed)
    per = [n_total // 3 + (1 if i < n_total % 3 else 0) for i in range(3)]
    out = []
    for (t, pool), k in zip(sorted(pools.items()), per):
        pool.sort(key=lambda r: r["complaint_id"])
        out.extend(rng.sample(pool, min(k, len(pool))))
        print(f"  {t}: {len(pool)} eligible complaints since {since}, sampled {min(k, len(pool))}")
    cache.write_text("\n".join(json.dumps(r) for r in out), encoding="utf-8")
    return out


def complaint_text(r):
    parts = [f"CFPB consumer complaint {r['complaint_id']} against {ENTITIES[r['entity']]} ({r['entity']}), received {r['date']}.",
             f"Product: {r['product']}." + (f" Sub-product: {r['sub_product']}." if r["sub_product"] else ""),
             f"Issue: {r['issue']}." + (f" Sub-issue: {r['sub_issue']}." if r["sub_issue"] else ""),
             f"State: {r['state'] or 'unknown'}. Submitted via: {r['submitted_via']}. Timely response: {r['timely']}.",
             f"Company response to consumer: {r['company_response']}."]
    if r["public_response"]:
        parts.append(f"Company public response: {r['public_response']}.")
    if r["tags"]:
        parts.append(f"Tags: {r['tags']}.")
    return " ".join(parts)


def ingest_complaints(conn, n_total):
    rows = build_complaint_sample(n_total)
    ids = [f"cfpb-{r['complaint_id']}" for r in rows]
    have = {r[0] for r in conn.execute("select doc_id from document_chunks where doc_id = any(%s)", (ids,)).fetchall()}
    todo = [r for r in rows if f"cfpb-{r['complaint_id']}" not in have]
    print(f"complaints: {len(have)} already stored, {len(todo)} to ingest")
    for s in range(0, len(todo), 64):
        if db_size_mb(conn) > MAX_DB_MB:
            print(f"STOP: database over {MAX_DB_MB} MB budget"); return
        part = todo[s : s + 64]
        texts, metas = [], []
        for r in part:
            body = complaint_text(r)
            chunks = structure_chunks([Block("text", body)], count_tokens)
            for i, ch in enumerate(chunks):
                texts.append(ch.content); metas.append((r, i, ch))
        vecs = embed_passages(texts)
        out = []
        for (r, i, ch), v in zip(metas, vecs):
            doc_id = f"cfpb-{r['complaint_id']}"
            meta = {"chunk_mode": "all", "tokens": ch.tokens, "product": r["product"], "sub_product": r["sub_product"],
                    "issue": r["issue"], "sub_issue": r["sub_issue"], "state": r["state"],
                    "company_response": r["company_response"], "complaint_id": r["complaint_id"]}
            out.append((f"{doc_id}:all:{i}", doc_id, "cfpb_complaint", r["entity"], date.fromisoformat(r["date"]),
                        r["issue"], i, ch.content, Jsonb(meta), v))
        insert_rows(conn, out)
        print(f"  complaints {min(s + 64, len(todo))}/{len(todo)}  db={db_size_mb(conn):.0f}MB", flush=True)


# ----------------------------------------------------------------------------- EDGAR
_last_sec = [0.0]


def sec_get(url, **kw):
    wait = 0.15 - (time.time() - _last_sec[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        r = httpx.get(url, headers={"User-Agent": SEC_UA}, timeout=120, follow_redirects=True, **kw)
        _last_sec[0] = time.time()
        if r.status_code == 200:
            return r
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def list_10ks(ticker, n):
    cik = CIKS[ticker]
    subs = sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    found, sets = [], [subs["filings"]["recent"]]
    for f in subs["filings"].get("files", []):
        sets.append(None); sets[-1] = f["name"]
    for s in sets:
        if len(found) >= n:
            break
        rec = s if isinstance(s, dict) else sec_get("https://data.sec.gov/submissions/" + s).json()
        for form, fd, rd, acc, prim in zip(rec["form"], rec["filingDate"], rec["reportDate"], rec["accessionNumber"], rec["primaryDocument"]):
            if form == "10-K":
                found.append({"ticker": ticker, "filing_date": fd, "report_date": rd, "accession": acc, "primary": prim})
    return sorted(found, key=lambda x: x["filing_date"], reverse=True)[:n]


def filing_docs(f):
    """Primary doc, plus the largest non-exhibit .htm if it is much bigger (WFC puts the annual report there)."""
    cik = str(int(CIKS[f["ticker"]]))
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{f['accession'].replace('-', '')}"
    docs = [f["primary"]]
    try:
        items = sec_get(base + "/index.json").json()["directory"]["item"]
        cands = [(int(i["size"] or 0), i["name"]) for i in items
                 if i["name"].endswith(".htm") and not re.match(r"(R\d+|.*ex\d.*|.*-index.*)\.htm", i["name"], re.I)]
        if cands:
            big = max(cands)
            prim_size = next((s for s, n in cands if n == f["primary"]), 0)
            if big[1] != f["primary"] and big[0] > 3 * max(prim_size, 1):
                docs.append(big[1])
    except Exception as e:  # index is best-effort
        print("  index.json failed:", e)
    return [(d, f"{base}/{d}") for d in docs]


def _is_bold(el: Tag, text: str) -> bool:
    bold = 0
    for sp in el.find_all(True):
        if sp.name in ("b", "strong") or BOLD_RE.search(sp.get("style", "") or ""):
            bold += len(sp.get_text())
    if el.name in ("b", "strong") or BOLD_RE.search(el.get("style", "") or ""):
        return True
    return bold >= 0.9 * len(text)


BLOCK_TAGS = {"div", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "body", "ul", "ol", "td", "th"}


def parse_blocks(html: bytes):
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(["script", "style", "ix:header"]):
        t.decompose()
    blocks: list[Block] = []

    def has_block_child(el):
        return el.find(lambda t: isinstance(t, Tag) and (t.name == "table" or t.name in BLOCK_TAGS)) is not None

    def table_block(tb):
        rows = []
        for tr in tb.find_all("tr"):
            cells = []
            for td in tr.find_all(["td", "th"]):
                c = norm_ws(td.get_text(" "))
                if c in ("", "$", ")", "%", "—$"):
                    continue
                if c.startswith("(") and not c.endswith(")") and re.search(r"\d", c):
                    c += ")"
                cells.append(c)
            if cells:
                rows.append(cells)
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            blocks.append(Block("table", rows=rows))
        elif rows:
            blocks.append(Block("text", text=" ".join(" ".join(r) for r in rows)))

    def walk(el):
        for ch in el.children:
            if not isinstance(ch, Tag):
                continue
            if ch.name == "table":
                table_block(ch)
            elif ch.name in BLOCK_TAGS and has_block_child(ch):
                walk(ch)
            elif ch.name in BLOCK_TAGS or ch.name in ("span", "font", "a", "b", "strong"):
                text = norm_ws(ch.get_text(" "))
                if not text or NOISE_RE.match(text):
                    continue
                short = len(text) < 160
                if short and (ch.name in ("h1", "h2", "h3", "h4", "h5", "h6") or re.match(r"^item\s+\d", text, re.I)
                              or _is_bold(ch, text)):
                    blocks.append(Block("heading", text=text))
                else:
                    blocks.append(Block("text", text=text))
            else:
                walk(ch)

    walk(soup.body or soup)
    return blocks


def pick_chunks(chunks, limit):
    """(index, chunk) pairs. With a limit, keep a contiguous run that starts where the results discussion
    begins (first table mentioning net income), so a small sample holds the headline figures."""
    pairs = list(enumerate(chunks))
    if not limit or len(pairs) <= limit:
        return pairs
    start = next((i for i, c in pairs if " | " in c.content and re.search(r"\bnet income\b", c.content, re.I)), 0)
    start = max(0, min(start - 5, len(pairs) - limit))
    return pairs[start : start + limit]


def ingest_filings(conn, n_per_company, modes, tickers=tuple(CIKS), max_chunks=0):
    for ticker in tickers:
        for f in list_10ks(ticker, n_per_company):
            docs = filing_docs(f)
            if max_chunks:
                docs = docs[-1:]   # sample mode: only the document holding the financials
            for docname, url in docs:
                stem = docname.rsplit(".", 1)[0]
                doc_id = f"{ticker}-10K-{f['filing_date']}-{stem}"
                for mode in modes:
                    if db_size_mb(conn) > MAX_DB_MB:
                        print(f"STOP: database over {MAX_DB_MB} MB budget"); return
                cache = DATA / "raw" / f"{doc_id}.htm"
                if not cache.exists():
                    print(f"fetching {url}", flush=True)
                    cache.write_bytes(sec_get(url).content)
                t0 = time.time()
                blocks = parse_blocks(cache.read_bytes())
                print(f"{doc_id}: {len(blocks)} blocks parsed in {time.time() - t0:.0f}s", flush=True)
                meta = {"accession": f["accession"], "url": url, "fiscal_year": int(f["report_date"][:4]), "form": "10-K"}
                fd = date.fromisoformat(f["filing_date"])
                for mode in modes:
                    if mode == "structure":
                        chunks = structure_chunks(blocks, count_tokens)
                    else:
                        chunks = fixed_chunks(blocks_to_text(blocks), token_offsets)
                    t0 = time.time()
                    new, total = store_chunks(conn, doc_id, "10-K", ticker, fd, mode, pick_chunks(chunks, max_chunks), meta)
                    print(f"  {mode}: {total} chunks ({new} new) in {time.time() - t0:.0f}s db={db_size_mb(conn):.0f}MB", flush=True)
                    if db_size_mb(conn) > MAX_DB_MB:
                        print(f"STOP: database over {MAX_DB_MB} MB budget"); return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complaints", type=int, default=2000)
    ap.add_argument("--filings", type=int, default=2, help="10-Ks per company (latest first)")
    ap.add_argument("--modes", default="structure,fixed")
    ap.add_argument("--skip-complaints", action="store_true")
    ap.add_argument("--skip-filings", action="store_true")
    ap.add_argument("--tickers", default=",".join(CIKS))
    ap.add_argument("--max-chunks", type=int, default=0, help="cap filing chunks per document (0 = all)")
    a = ap.parse_args()
    conn = get_conn()
    init_schema(conn)
    print(f"db size at start: {db_size_mb(conn):.0f} MB (budget {MAX_DB_MB} MB)")
    if not a.skip_complaints:
        ingest_complaints(conn, a.complaints)
    if not a.skip_filings:
        ingest_filings(conn, a.filings, a.modes.split(","), a.tickers.split(","), a.max_chunks)
    n = conn.execute("select source_type, metadata->>'chunk_mode', count(*) from document_chunks group by 1,2 order by 1,2").fetchall()
    print("stored:", n, f"db={db_size_mb(conn):.0f}MB")


if __name__ == "__main__":
    main()
