"""SQLite index: documents, chunks, an FTS5 keyword index and stored vectors.

Everything lives in one file so there is no server to run. Vector search is
an exact cosine scan over a cached numpy matrix, which is fast enough for the
tens of thousands of chunks a team's docs, services and postmortems produce.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .models import ParsedDocument, SearchFilters, SearchHit, SourceType
from .textutil import content_terms, tokenize

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    path TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    ingested_at TEXT NOT NULL,
    UNIQUE (source, path)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    text TEXT NOT NULL,
    section TEXT NOT NULL DEFAULT '',
    start_line INTEGER NOT NULL DEFAULT 0,
    end_line INTEGER NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}',
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(source_type);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, section, title, path, terms, tokenize = 'porter unicode61'
);
"""

# bm25() column weights: text, section, title, path, terms.
_BM25_WEIGHTS = "1.0, 2.5, 2.0, 1.5, 1.0"
_MAX_QUERY_TERMS = 48


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder than the one in use."""


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._writes = 0
        self._vector_cache: tuple[tuple[int, int], np.ndarray, np.ndarray] | None = None
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ meta

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def ensure_embedder(self, name: str, dim: int) -> None:
        """Record the embedder, or fail if the index was built with another one."""
        current = self.get_meta("embedder")
        if current is None or self.chunk_count() == 0:
            self.set_meta("embedder", name)
            self.set_meta("embedding_dim", str(dim))
            return
        if current != name:
            raise EmbedderMismatchError(
                f"This index was built with embedder '{current}' but '{name}' is configured. "
                "Vectors from different embedders are not comparable: use the original "
                "embedder, or delete the index file and ingest again."
            )

    # ---------------------------------------------------------------- writes

    def document_hash(self, source: str, path: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash FROM documents WHERE source = ? AND path = ?", (source, path)
            ).fetchone()
        return row["content_hash"] if row else None

    def document_paths(self, source: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM documents WHERE source = ?", (source,)
            ).fetchall()
        return {r["path"] for r in rows}

    def replace_document(
        self, source: str, doc: ParsedDocument, content_hash: str, embeddings: np.ndarray
    ) -> int:
        """Insert or fully replace one document and its chunks. Returns the chunk count."""
        if len(doc.chunks) != len(embeddings):
            raise ValueError("One embedding is required per chunk.")
        with self._lock, self._conn:
            self._delete_document(source, doc.path)
            cursor = self._conn.execute(
                "INSERT INTO documents (source, path, source_type, title, content_hash, metadata, "
                "ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    source,
                    doc.path,
                    doc.source_type.value,
                    doc.title,
                    content_hash,
                    json.dumps(doc.metadata, default=str),
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            document_id = cursor.lastrowid
            for ordinal, (chunk, vector) in enumerate(zip(doc.chunks, embeddings, strict=True)):
                chunk_type = (chunk.source_type or doc.source_type).value
                row = self._conn.execute(
                    "INSERT INTO chunks (document_id, ordinal, source_type, text, section, "
                    "start_line, end_line, metadata, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        document_id,
                        ordinal,
                        chunk_type,
                        chunk.text,
                        chunk.section,
                        chunk.start_line,
                        chunk.end_line,
                        json.dumps(chunk.metadata, default=str),
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                )
                # ``terms`` holds identifiers split into words (retryWithBackoff ->
                # retry with backoff) so keyword search matches natural-language queries.
                terms = " ".join(tokenize(f"{chunk.section} {chunk.text}"))
                self._conn.execute(
                    "INSERT INTO chunks_fts (rowid, text, section, title, path, terms) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (row.lastrowid, chunk.text, chunk.section, doc.title, doc.path, terms),
                )
            self._writes += 1
        return len(doc.chunks)

    def _delete_document(self, source: str, path: str) -> bool:
        row = self._conn.execute(
            "SELECT id FROM documents WHERE source = ? AND path = ?", (source, path)
        ).fetchone()
        if row is None:
            return False
        self._conn.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
            (row["id"],),
        )
        self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (row["id"],))
        self._conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
        self._writes += 1
        return True

    def delete_document(self, source: str, path: str) -> bool:
        with self._lock, self._conn:
            return self._delete_document(source, path)

    def delete_source(self, source: str) -> int:
        """Remove every document of a source. Returns how many were removed."""
        removed = 0
        with self._lock, self._conn:
            for path in sorted(self.document_paths(source)):
                removed += int(self._delete_document(source, path))
        return removed

    # --------------------------------------------------------------- filters

    @staticmethod
    def _filter_sql(filters: SearchFilters | None) -> tuple[str, list[Any]]:
        if filters is None or filters.is_empty():
            return "", []
        clauses: list[str] = []
        params: list[Any] = []
        if filters.source_types:
            marks = ", ".join("?" for _ in filters.source_types)
            clauses.append(f"c.source_type IN ({marks})")
            params.extend(t.value for t in filters.source_types)
        if filters.sources:
            marks = ", ".join("?" for _ in filters.sources)
            clauses.append(f"d.source IN ({marks})")
            params.extend(filters.sources)
        if filters.path_prefix:
            escaped = (
                filters.path_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            clauses.append("d.path LIKE ? ESCAPE '\\'")
            params.append(escaped + "%")
        if filters.service:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(d.metadata, '$.services') "
                "WHERE lower(json_each.value) = lower(?))"
            )
            params.append(filters.service)
        return " AND " + " AND ".join(clauses), params

    # ---------------------------------------------------------------- search

    def keyword_search(
        self, query: str, limit: int, filters: SearchFilters | None = None
    ) -> list[tuple[int, float]]:
        """BM25 over the FTS index. Returns ``(chunk_id, score)`` with higher = better."""
        terms = list(dict.fromkeys(content_terms(query)))[:_MAX_QUERY_TERMS]
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        where, params = self._filter_sql(filters)
        sql = (
            f"SELECT chunks_fts.rowid AS id, bm25(chunks_fts, {_BM25_WEIGHTS}) AS rank "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN documents d ON d.id = c.document_id "
            f"WHERE chunks_fts MATCH ?{where} ORDER BY rank LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, [match, *params, limit]).fetchall()
        return [(r["id"], -float(r["rank"])) for r in rows]

    def _vectors(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            version = (self._conn.execute("PRAGMA data_version").fetchone()[0], self._writes)
            if self._vector_cache is not None and self._vector_cache[0] == version:
                return self._vector_cache[1], self._vector_cache[2]
            rows = self._conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            if rows:
                matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            else:
                matrix = np.zeros((0, 1), dtype=np.float32)
            self._vector_cache = (version, ids, matrix)
            return ids, matrix

    def vector_search(
        self, query_vector: np.ndarray, limit: int, filters: SearchFilters | None = None
    ) -> list[tuple[int, float]]:
        """Exact cosine search. Returns ``(chunk_id, similarity)``, best first."""
        ids, matrix = self._vectors()
        if len(ids) == 0:
            return []
        if matrix.shape[1] != query_vector.shape[0]:
            raise EmbedderMismatchError(
                f"Query vector has {query_vector.shape[0]} dimensions but the index stores "
                f"{matrix.shape[1]}. Use the embedder the index was built with."
            )
        scores = matrix @ query_vector.astype(np.float32)
        where, params = self._filter_sql(filters)
        if where:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id "
                    f"WHERE 1 = 1{where}",
                    params,
                ).fetchall()
            allowed = np.isin(ids, np.array([r["id"] for r in rows], dtype=np.int64))
            scores = np.where(allowed, scores, -np.inf)
        limit = min(limit, len(ids))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [(int(ids[i]), float(scores[i])) for i in top if np.isfinite(scores[i])]

    def get_hits(self, chunk_ids: list[int]) -> dict[int, SearchHit]:
        if not chunk_ids:
            return {}
        marks = ", ".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.text, c.section, c.start_line, c.end_line, c.source_type, "
                "c.metadata AS chunk_meta, d.path, d.source, d.title, d.metadata AS doc_meta "
                f"FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id IN ({marks})",
                chunk_ids,
            ).fetchall()
        return {
            r["id"]: SearchHit(
                chunk_id=r["id"],
                score=0.0,
                text=r["text"],
                section=r["section"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                path=r["path"],
                source=r["source"],
                source_type=SourceType(r["source_type"]),
                title=r["title"],
                metadata=json.loads(r["chunk_meta"]),
                doc_metadata=json.loads(r["doc_meta"]),
            )
            for r in rows
        }

    # ----------------------------------------------------------------- stats

    def chunk_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def services(self) -> list[str]:
        """Every service name that documents are tagged with."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT json_each.value AS service FROM documents, "
                "json_each(documents.metadata, '$.services') ORDER BY service"
            ).fetchall()
        return [str(r["service"]) for r in rows]

    def sources(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT d.source, COUNT(DISTINCT d.id) AS documents, COUNT(c.id) AS chunks, "
                "MAX(d.ingested_at) AS last_ingested FROM documents d "
                "LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.source ORDER BY d.source"
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            documents = self._conn.execute(
                "SELECT source_type, COUNT(*) AS n FROM documents GROUP BY source_type"
            ).fetchall()
            chunks = self._conn.execute(
                "SELECT source_type, COUNT(*) AS n FROM chunks GROUP BY source_type"
            ).fetchall()
        return {
            "embedder": self.get_meta("embedder"),
            "documents": {r["source_type"]: r["n"] for r in documents},
            "chunks": {r["source_type"]: r["n"] for r in chunks},
            "total_documents": sum(r["n"] for r in documents),
            "total_chunks": sum(r["n"] for r in chunks),
            "sources": self.sources(),
        }
