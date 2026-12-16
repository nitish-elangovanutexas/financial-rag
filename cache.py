"""Semantic cache: cosine >= 0.93 AND identical (entity, period, filters) scope.

A paraphrase about a different bank or fiscal year is never served from another
scope's entry, however similar the embeddings are.
"""
import numpy as np

from scope import extract_scope

THRESHOLD = 0.93


class SemanticCache:
    def __init__(self, threshold: float = THRESHOLD, embed=None):
        self.threshold = threshold
        self._embed = embed          # callable str -> vector; defaults to the bge query embedder
        self._entries: dict[tuple, list[tuple[np.ndarray, object, str]]] = {}
        self.hits = 0
        self.misses = 0

    def _vec(self, query):
        if self._embed is None:
            from common import embed_query
            self._embed = embed_query
        v = np.asarray(self._embed(query), dtype="float32")
        return v / (np.linalg.norm(v) or 1.0)

    def get(self, query, filters=None, vec=None):
        """-> (value | None, similarity | None)"""
        scope = extract_scope(query, filters)
        v = vec if vec is not None else self._vec(query)
        best, best_sim = None, -1.0
        for ev, val, _ in self._entries.get(scope, []):
            sim = float(np.dot(ev, v))
            if sim > best_sim:
                best, best_sim = val, sim
        if best is not None and best_sim >= self.threshold:
            self.hits += 1
            return best, best_sim
        self.misses += 1
        return None, (best_sim if best is not None else None)

    def put(self, query, value, filters=None, vec=None):
        scope = extract_scope(query, filters)
        v = vec if vec is not None else self._vec(query)
        self._entries.setdefault(scope, []).append((v, value, query))

    def __len__(self):
        return sum(len(v) for v in self._entries.values())
