"""Rule-based extraction of entity / period from a question (used for retrieval filters and cache scoping)."""
import re

ENTITY_PATTERNS = {
    "JPM": re.compile(r"\b(jpm|jpmorgan|jp morgan|chase)\b", re.I),
    "BAC": re.compile(r"\b(bac|bank of america|bofa)\b", re.I),
    "WFC": re.compile(r"\b(wfc|wells fargo)\b", re.I),
}
YEAR_RE = re.compile(r"\b(?:fy\s?|fiscal\s+(?:year\s+)?)?(20[12]\d)\b", re.I)
QUARTER_RE = re.compile(r"\bq([1-4])\b", re.I)


def extract_entity(query: str):
    hits = [t for t, p in ENTITY_PATTERNS.items() if p.search(query)]
    return hits[0] if len(hits) == 1 else None   # none or ambiguous -> no entity filter


def extract_period(query: str):
    y = YEAR_RE.findall(query)
    if not y:
        return None
    q = QUARTER_RE.search(query)
    period = max(y)
    return f"{period}-Q{q.group(1)}" if q else period


# Embeddings put "net income" and "net interest income" above the 0.93 threshold, so the words that change
# the answer must match too. Longest phrases first. Metrics not listed here are NOT protected.
METRIC_RE = re.compile(
    r"net interest income|noninterest expense|noninterest income|net income|revenue|total assets|deposits|loans|"
    r"provision|allowance|employees|headcount|cet1|common equity tier 1|capital ratio|equity|dividend", re.I)
CHANGE_RE = re.compile(r"\b(change[ds]?|growth|grew|increase[ds]?|decrease[ds]?|decline[ds]?|ratio of|average|mean|sum)\b", re.I)


def signature(query: str) -> str:
    parts = {m.lower() for m in METRIC_RE.findall(query)}
    parts |= set(re.findall(r"\d{4}-\d{2}-\d{2}|\b20[12]\d\b", query))
    parts |= set(re.findall(r"\b[A-Z]{2}\b", query))          # state codes
    if CHANGE_RE.search(query):
        parts.add("change")
    return "|".join(sorted(parts))


def extract_scope(query: str, filters: dict | None = None):
    """-> (entity, period, canonical filters tuple). Explicit filters override extracted values."""
    f = {k: v for k, v in (filters or {}).items() if v not in (None, "")}
    entity = f.pop("entity", None) or extract_entity(query)
    period = f.pop("period", None) or extract_period(query)
    return (entity.upper() if entity else None, period, tuple(sorted((k, str(v)) for k, v in f.items())), signature(query))
