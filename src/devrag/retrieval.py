"""Hybrid retrieval: BM25 keyword search and vector search fused with reciprocal rank fusion.

Engineering questions mix exact identifiers (``PoolTimeoutError``,
``INC-1042``, ``retry_with_backoff``) with loose descriptions ("checkout is
slow after deploys"). Keyword search is precise on the former, vector search
is forgiving on the latter, and rank fusion needs no score calibration
between the two.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .embeddings import Embedder
from .models import SearchFilters, SearchHit
from .store import Store
from .textutil import STOPWORDS, content_terms

RRF_K = 60
MODES = ("hybrid", "keyword", "vector")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def _identifiers(text: str) -> set[str]:
    """Identifier-like words, normalised so ``retry_with_backoff`` equals ``retryWithBackoff``."""
    found = {match.replace("_", "").lower() for match in _IDENTIFIER.findall(text)}
    return found - STOPWORDS


def subject_votes(query: str, hit: SearchHit) -> int:
    """Extra rank-fusion votes for a chunk that is *about* something the query names.

    A chunk that defines ``retryWithBackoff`` should beat chunks that merely call it, and
    the diagram chunk for the "Checkout API" component should beat chunks where Checkout API
    is only a neighbour. Exact identifier matches count double.
    """
    symbol = str(hit.metadata.get("symbol") or "")
    if symbol:
        if set(_IDENTIFIER.findall(symbol)) & set(_IDENTIFIER.findall(query)):
            return 2
        if _identifiers(symbol) & _identifiers(query):
            return 1
    component = str(hit.metadata.get("component") or "")
    if component:
        core = set(content_terms(re.sub(r"\([^)]*\)", " ", component)))
        if core and core <= set(content_terms(query)):
            return 1
    return 0


class Retriever:
    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(
        self,
        query: str,
        k: int = 8,
        filters: SearchFilters | None = None,
        mode: str = "hybrid",
        per_document: int = 3,
        candidates: int = 60,
    ) -> list[SearchHit]:
        """Return the ``k`` best chunks, at most ``per_document`` from any one file."""
        query = query.strip()
        if mode not in MODES:
            raise ValueError(f"Unknown search mode '{mode}'. Use one of: {', '.join(MODES)}.")
        if not query or k <= 0:
            return []
        candidates = max(candidates, k * 4)

        keyword: list[tuple[int, float]] = []
        vector: list[tuple[int, float]] = []
        if mode in ("hybrid", "keyword"):
            keyword = self.store.keyword_search(query, candidates, filters)
        if mode in ("hybrid", "vector"):
            self.store.ensure_embedder(self.embedder.name, self.embedder.dim)
            query_vector = self.embedder.embed([query])[0]
            floor = max(getattr(self.embedder, "min_similarity", 0.0), 1e-6)
            floor_alone = max(getattr(self.embedder, "min_similarity_alone", 0.0), floor)
            matched = {chunk_id for chunk_id, _ in keyword}
            vector = [
                (chunk_id, similarity)
                for chunk_id, similarity in self.store.vector_search(
                    query_vector, candidates, filters
                )
                if similarity >= (floor if chunk_id in matched else floor_alone)
            ]

        scores: dict[int, float] = defaultdict(float)
        keyword_rank: dict[int, int] = {}
        vector_rank: dict[int, int] = {}
        similarity_of: dict[int, float] = {}
        for rank, (chunk_id, _) in enumerate(keyword, 1):
            scores[chunk_id] += 1.0 / (RRF_K + rank)
            keyword_rank[chunk_id] = rank
        for rank, (chunk_id, similarity) in enumerate(vector, 1):
            scores[chunk_id] += 1.0 / (RRF_K + rank)
            vector_rank[chunk_id] = rank
            similarity_of[chunk_id] = similarity

        hits = self.store.get_hits(list(scores))
        for chunk_id, hit in hits.items():
            scores[chunk_id] += subject_votes(query, hit) / (RRF_K + 1)
        ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
        results: list[SearchHit] = []
        per_file: dict[tuple[str, str], int] = defaultdict(int)
        for chunk_id in ordered:
            hit = hits.get(chunk_id)
            if hit is None:
                continue
            key = (hit.source, hit.path)
            if per_document > 0 and per_file[key] >= per_document:
                continue
            per_file[key] += 1
            hit.score = scores[chunk_id]
            hit.keyword_rank = keyword_rank.get(chunk_id)
            hit.vector_rank = vector_rank.get(chunk_id)
            hit.similarity = similarity_of.get(chunk_id)
            results.append(hit)
            if len(results) >= k:
                break
        return results
