import numpy as np

from cache import SemanticCache
from scope import extract_entity, extract_period, extract_scope


def unit(v):
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v)


def test_scope_extraction():
    assert extract_entity("What was JPMorgan's net income?") == "JPM"
    assert extract_entity("Compare Wells Fargo and Bank of America") is None   # ambiguous
    assert extract_period("revenue in fiscal 2024") == "2024"
    assert extract_period("Q3 2025 results") == "2025-Q3"
    assert extract_period("no period here") is None


def test_hit_on_same_scope_above_threshold():
    c = SemanticCache(threshold=0.93)
    q = "JPMorgan net income 2024"
    c.put(q, "ANSWER", vec=unit([1, 0, 0]))
    val, sim = c.get(q, vec=unit([1, 0.1, 0]))      # cosine ~0.995
    assert val == "ANSWER" and sim > 0.93


def test_miss_below_threshold():
    c = SemanticCache()
    c.put("JPMorgan net income 2024", "A", vec=unit([1, 0, 0]))
    val, sim = c.get("JPMorgan net income 2024", vec=unit([1, 1, 0]))   # cosine ~0.71
    assert val is None and sim < 0.93


def test_identical_embedding_different_entity_is_a_miss():
    c = SemanticCache()
    v = unit([1, 2, 3])
    c.put("JPMorgan net income 2024", "JPM-ANSWER", vec=v)
    val, _ = c.get("Bank of America net income 2024", vec=v)   # cosine 1.0 but other entity
    assert val is None


def test_identical_embedding_different_period_is_a_miss():
    c = SemanticCache()
    v = unit([1, 2, 3])
    c.put("JPMorgan net income 2024", "FY24", vec=v)
    val, _ = c.get("JPMorgan net income 2025", vec=v)
    assert val is None


def test_filters_must_match():
    c = SemanticCache()
    v = unit([1, 2, 3])
    c.put("JPMorgan complaints 2025", "A", filters={"source_type": "cfpb_complaint"}, vec=v)
    assert c.get("JPMorgan complaints 2025", filters={"source_type": "10-K"}, vec=v)[0] is None
    assert c.get("JPMorgan complaints 2025", filters={"source_type": "cfpb_complaint"}, vec=v)[0] == "A"
    assert c.get("JPMorgan complaints 2025", vec=v)[0] is None     # no filter != filter


def test_explicit_filter_overrides_extraction():
    assert extract_scope("net income 2024", {"entity": "wfc"})[0] == "WFC"


def test_different_metric_year_or_date_is_a_different_scope():
    base = "What was JPMorgan's net income in 2025?"
    for other in ("What was JPMorgan's net interest income in 2025?",
                  "What was the percent change in JPMorgan's net income from 2024 to 2025?"):
        assert extract_scope(base) != extract_scope(other)
    assert extract_scope("Wells Fargo complaint from CA on 2025-01-04") != extract_scope("Wells Fargo complaint from CA on 2025-01-06")
    assert extract_scope(base) == extract_scope("For 2025, how much net income did JPMorgan report?")
