"""Embedding backends.

The default :class:`HashingEmbedder` needs no model download and is fully
deterministic, so a fresh clone can index and search offline. It captures
lexical overlap (including sub-word overlap through character n-grams), not
deep semantics; pair it with the keyword index, which devrag always does.

:class:`FastEmbedEmbedder` is the optional neural backend (the ``semantic``
extra: ``uv sync --extra semantic``).
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .textutil import STOPWORDS, tokenize


class Embedder(Protocol):
    name: str
    dim: int
    # Vector matches below this cosine similarity are treated as noise and dropped;
    # matches that keyword search did not also find must reach ``min_similarity_alone``.
    min_similarity: float
    min_similarity_alone: float

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 matrix of L2-normalised rows."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Signed feature hashing over words, word bigrams and character trigrams."""

    # Unrelated texts still collide in a few hash buckets and score up to about 0.13, while
    # real matches score 0.15 and up (measured on the sample corpus). A match that keyword
    # search also found only needs to clear the lower bar; a match found by vectors alone
    # must clear the higher one, or irrelevant questions would always get an "answer".
    min_similarity = 0.1
    min_similarity_alone = 0.2

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> Counter[str]:
        words = [t for t in tokenize(text) if t not in STOPWORDS]
        features: Counter[str] = Counter()
        for word in words:
            features[f"w:{word}"] += 1.0
            if len(word) > 4:
                padded = f"^{word}$"
                for i in range(len(padded) - 2):
                    features[f"c:{padded[i : i + 3]}"] += 0.35
        for left, right in zip(words, words[1:], strict=False):
            features[f"b:{left}_{right}"] += 0.5
        return features

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in self._features(text).items():
                data = feature.encode("utf-8")
                index = zlib.crc32(data) % self.dim
                sign = 1.0 if zlib.adler32(data) & 1 else -1.0
                # Sub-linear term frequency keeps long chunks from dominating.
                weight = 1.0 + math.log(count) if count >= 1 else count
                matrix[row, index] += sign * weight
        return _normalise(matrix)


class FastEmbedEmbedder:
    """Neural embeddings through the optional ``fastembed`` package (ONNX, CPU)."""

    # No noise floor: the right cut-off depends on the model, so ranking alone decides.
    min_similarity = 0.0
    min_similarity_alone = 0.0

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "The fastembed backend needs an optional dependency. From a clone of the "
                'repository run: uv sync --extra semantic (or: pip install -e ".[semantic]")'
            ) from exc
        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"
        self.dim = int(next(iter(self._model.embed(["dimension probe"]))).shape[0])

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.vstack(list(self._model.embed(list(texts)))))


def get_embedder(spec: str = "hashing") -> Embedder:
    """Build an embedder from a spec such as ``hashing``, ``hashing:1024`` or ``fastembed:<model>``."""
    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    if kind == "hashing":
        return HashingEmbedder(int(arg)) if arg else HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(arg) if arg else FastEmbedEmbedder()
    raise ValueError(f"Unknown embedder '{spec}'. Use 'hashing' or 'fastembed[:model]'.")
