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
from .textutil import content_terms

RRF_K = 60
# A query word found in at most this many chunks is distinctive: the chunks that contain it
# get one extra fusion vote. Without it, rank fusion lets chunks that share only common words
# ("service", "orders") outrank the one chunk that says "fraud", because keyword rank 1 and
# rank 3 are worth almost the same and the vector list (word overlap, for the hashing
# embedder) does not weigh rare words more.
RARE_TERM_CHUNKS = 3
_MAX_RARE_CHECKS = 12  # query words looked up for rarity; long pasted errors stay cheap
MODES = ("hybrid", "keyword", "vector")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def _normalise(identifier: str) -> str:
    """``retry_with_backoff`` and ``retryWithBackoff`` both become ``retrywithbackoff``."""
    return identifier.replace("_", "").lower()


def _code_words(text: str) -> set[str]:
    """Words written like code: snake_case, camelCase or PascalCase, or letters with digits.

    A plain word is not one. A question that says "search" or "devrag" is not naming a
    function ``search`` or a class ``DevRag``; one that says ``PoolTimeoutError`` is.
    """
    words = set()
    for word in _IDENTIFIER.findall(text):
        core = word.strip("_")
        if (
            "_" in core
            or (any(c.islower() for c in core) and any(c.isupper() for c in core[1:]))
            or (any(c.isdigit() for c in core) and any(c.isalpha() for c in core))
        ):
            words.add(word)
    return words


def _defined_names(symbol: str) -> set[str]:
    """What a chunk defines: ``DevRag.search`` defines ``search``; ``a, b`` defines both."""
    return {part.strip().rsplit(".", 1)[-1] for part in symbol.split(",") if part.strip()}


def subject_votes(query: str, hit: SearchHit) -> int:
    """Extra rank-fusion votes for a chunk that is *about* something the query names.

    A chunk that defines ``retryWithBackoff`` should beat chunks that merely call it, and
    the diagram chunk for the "Checkout API" component should beat chunks where Checkout API
    is only a neighbour. A symbol counts only when the query writes it like code and the
    chunk defines that very name (not a method of a class the query names); an exact match
    counts double, the same name in another case style once.
    """
    symbol = str(hit.metadata.get("symbol") or "")
    if symbol:
        asked = _code_words(query)
        defined = _defined_names(symbol)
        if asked & defined:
            return 2
        if {_normalise(word) for word in asked} & {_normalise(name) for name in defined}:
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

        # Only fusion needs this: keyword search alone already weighs rare words (BM25).
        rare = self._rare_term_share(query, filters) if mode == "hybrid" and keyword else {}
        hits = self.store.get_hits(list(scores))
        for chunk_id, hit in hits.items():
            votes = subject_votes(query, hit) + rare.get(chunk_id, 0.0)
            scores[chunk_id] += votes / (RRF_K + 1)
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

    def _rare_term_share(self, query: str, filters: SearchFilters | None) -> dict[int, float]:
        """For each chunk, the share of the query's rare words it contains (0 to 1).

        A word is rare when at most ``RARE_TERM_CHUNKS`` chunks contain it. A chunk counts
        only if it holds at least two of them: the words a question is about tend to appear
        together, while a single rare word is too often just an ordinary word that a small
        corpus happens to contain once ("happens", "many", "set"). Using the share, not a
        flat vote, keeps one stray rare word ("high" inside a metric name) from weighing as
        much as the words that matter.
        """
        matched: dict[int, int] = defaultdict(int)
        rare_words = 0
        for term in list(dict.fromkeys(content_terms(query)))[:_MAX_RARE_CHECKS]:
            matches = self.store.keyword_search(term, RARE_TERM_CHUNKS + 1, filters)
            if 0 < len(matches) <= RARE_TERM_CHUNKS:
                rare_words += 1
                for chunk_id, _ in matches:
                    matched[chunk_id] += 1
        return {chunk_id: count / rare_words for chunk_id, count in matched.items() if count >= 2}
