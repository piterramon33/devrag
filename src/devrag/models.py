"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SourceType(StrEnum):
    """The four kinds of engineering knowledge devrag understands."""

    DOCS = "docs"
    CODE = "code"
    INCIDENT = "incident"
    DIAGRAM = "diagram"

    @classmethod
    def parse(cls, value: str) -> SourceType:
        aliases = {
            "doc": cls.DOCS,
            "documentation": cls.DOCS,
            "incidents": cls.INCIDENT,
            "postmortem": cls.INCIDENT,
            "diagrams": cls.DIAGRAM,
            "repo": cls.CODE,
        }
        key = value.strip().lower()
        if key in aliases:
            return aliases[key]
        return cls(key)


@dataclass
class Chunk:
    """One retrievable passage.

    ``text`` is what gets embedded, indexed and shown. ``section`` is the
    human-readable locator inside the file: a heading path for docs, a symbol
    name for code, a section name for incidents, a diagram name for diagrams.
    """

    text: str
    section: str = ""
    start_line: int = 0
    end_line: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    # Overrides the document's type, e.g. a Mermaid block embedded in a doc.
    source_type: SourceType | None = None


@dataclass
class ParsedDocument:
    """A file after parsing, ready to be embedded and stored."""

    path: str
    source_type: SourceType
    title: str
    chunks: list[Chunk]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchFilters:
    """Restrict retrieval. Empty fields mean "no restriction"."""

    source_types: list[SourceType] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    path_prefix: str = ""
    service: str = ""

    def is_empty(self) -> bool:
        return not (self.source_types or self.sources or self.path_prefix or self.service)


@dataclass
class SearchHit:
    chunk_id: int
    score: float
    text: str
    section: str
    start_line: int
    end_line: int
    path: str
    source: str
    source_type: SourceType
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_metadata: dict[str, Any] = field(default_factory=dict)
    keyword_rank: int | None = None
    vector_rank: int | None = None
    similarity: float | None = None

    @property
    def citation(self) -> str:
        """``source:path#L10-L42`` — stable enough to paste into a review."""
        location = f"{self.source}:{self.path}"
        if self.start_line and self.end_line and self.end_line != self.start_line:
            return f"{location}#L{self.start_line}-L{self.end_line}"
        if self.start_line:
            return f"{location}#L{self.start_line}"
        return location

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 6),
            "citation": self.citation,
            "source": self.source,
            "path": self.path,
            "source_type": self.source_type.value,
            "title": self.title,
            "section": self.section,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "text": self.text,
            "metadata": self.metadata,
            "doc_metadata": self.doc_metadata,
            "keyword_rank": self.keyword_rank,
            "vector_rank": self.vector_rank,
            "similarity": None if self.similarity is None else round(self.similarity, 4),
        }
