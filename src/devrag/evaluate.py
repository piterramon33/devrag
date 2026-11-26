"""Measure retrieval quality against a small file of questions with known answers.

Retrieval is the part of a RAG system that silently gets worse: a chunking
tweak or a new embedder can drop the right passage out of the top results
without any error. ``devrag eval`` turns that into a number you can track.

Case file (YAML)::

    - question: How do I roll back a checkout deploy?
      expect: [runbooks/checkout-latency.md]   # any of these path fragments counts
      type: docs                               # optional source-type filter
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .models import SearchFilters, SourceType
from .retrieval import Retriever


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not all(
        isinstance(c, dict) and c.get("question") for c in cases
    ):
        raise ValueError("An eval file must be a YAML list of objects with a 'question' key.")
    return cases


def run_eval(
    retriever: Retriever, cases: list[dict[str, Any]], k: int = 5, mode: str = "hybrid"
) -> dict[str, Any]:
    """Return hit@1, hit@k and mean reciprocal rank, plus a per-question breakdown."""
    results = []
    for case in cases:
        expected = [
            str(e)
            for e in (
                [case["expect"]] if isinstance(case.get("expect"), str) else case.get("expect", [])
            )
        ]
        filters = SearchFilters([SourceType.parse(case["type"])]) if case.get("type") else None
        hits = retriever.search(case["question"], k=k, filters=filters, mode=mode, per_document=1)
        rank = next(
            (
                i
                for i, hit in enumerate(hits, 1)
                if any(fragment in hit.path for fragment in expected)
            ),
            None,
        )
        results.append(
            {
                "question": case["question"],
                "expected": expected,
                "rank": rank,
                "top": [hit.path for hit in hits[:3]],
            }
        )
    total = len(results) or 1
    return {
        "cases": len(results),
        "k": k,
        "mode": mode,
        "hit_at_1": sum(r["rank"] == 1 for r in results) / total,
        "hit_at_k": sum(r["rank"] is not None for r in results) / total,
        "mrr": sum(1 / r["rank"] for r in results if r["rank"]) / total,
        "results": results,
    }
