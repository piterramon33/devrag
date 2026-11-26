"""Ingestion pipeline: discover files, parse each by type, embed, store.

Ingestion is incremental. A file whose content hash is unchanged is skipped,
and files that disappeared from a folder are removed from the index, so
re-running ``devrag ingest`` on a schedule keeps the index in step with the
repository.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from ..embeddings import Embedder
from ..models import ParsedDocument, SourceType
from ..store import Store
from .code import parse_code
from .diagrams import caption_chunk, parse_diagram
from .discovery import IMAGE_EXTENSIONS, classify, discover, infer_services
from .docs import parse_docs
from .gitrepo import fetch_repo, is_git_url, repo_name
from .incidents import parse_incident

__all__ = ["ImageCaptioner", "IngestReport", "ingest_git", "ingest_path", "is_git_url"]

# Bump when parsing or chunking changes, so existing indexes re-ingest changed output.
PARSER_VERSION = "1"


class ImageCaptioner(Protocol):
    """Describes an image diagram in text. See :class:`devrag.llm.ClaudeImageCaptioner`."""

    name: str

    def caption(self, path: Path) -> str: ...


@dataclass
class IngestReport:
    source: str
    documents: dict[str, int] = field(default_factory=dict)
    chunks: int = 0
    unchanged: int = 0
    skipped: int = 0
    removed: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    commit: str | None = None

    @property
    def indexed(self) -> int:
        return sum(self.documents.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "indexed": self.indexed,
            "documents": self.documents,
            "chunks": self.chunks,
            "unchanged": self.unchanged,
            "skipped": self.skipped,
            "removed": self.removed,
            "errors": [{"path": path, "error": error} for path, error in self.errors],
            "warnings": self.warnings,
            "commit": self.commit,
        }


def _parse(
    relative: str, source_type: SourceType, text: str, file: Path, captioner: ImageCaptioner | None
) -> ParsedDocument:
    if source_type is SourceType.DOCS:
        return parse_docs(relative, text)
    if source_type is SourceType.CODE:
        return parse_code(relative, text)
    if source_type is SourceType.INCIDENT:
        return parse_incident(relative, text)
    if file.suffix.lower() in IMAGE_EXTENSIONS:
        if captioner is None:
            raise ValueError("Image diagrams need a captioner.")
        chunk = caption_chunk(relative, captioner.caption(file), captioner.name)
        return ParsedDocument(
            relative, SourceType.DIAGRAM, PurePosixPath(relative).name, [chunk], {"format": "image"}
        )
    return parse_diagram(relative, text)


def ingest_path(
    store: Store,
    embedder: Embedder,
    root: Path | str,
    *,
    source: str | None = None,
    forced_type: SourceType | None = None,
    captioner: ImageCaptioner | None = None,
    prune: bool = True,
    max_file_bytes: int = 1_000_000,
    extra_metadata: dict[str, Any] | None = None,
) -> IngestReport:
    """Index a file or folder. ``source`` names the corpus (defaults to the folder name)."""
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Nothing to ingest at {root}")
    base = root if root.is_dir() else root.parent
    source = source or base.name or "default"
    report = IngestReport(source=source)
    store.ensure_embedder(embedder.name, embedder.dim)

    seen: set[str] = set()
    for file in discover(root, max_file_bytes):
        relative = file.relative_to(base).as_posix()
        is_image = file.suffix.lower() in IMAGE_EXTENSIONS
        try:
            data = file.read_bytes()
        except OSError as exc:
            report.errors.append((relative, f"{type(exc).__name__}: {exc}"))
            continue
        if is_image:
            if captioner is None:
                report.skipped += 1
                continue
            text, source_type = "", SourceType.DIAGRAM
        else:
            if b"\x00" in data[:8192]:
                report.skipped += 1
                continue
            text = data.decode("utf-8", errors="replace")
            source_type = forced_type or classify(relative, text[:2000])
        if source_type is None:
            report.skipped += 1
            continue

        seen.add(relative)
        fingerprint = "|".join(
            [
                PARSER_VERSION,
                source_type.value,
                embedder.name,
                captioner.name if is_image and captioner else "",
            ]
        )
        digest = hashlib.sha256(fingerprint.encode("utf-8") + b"\x00" + data).hexdigest()
        if store.document_hash(source, relative) == digest:
            report.unchanged += 1
            continue
        try:
            document = _parse(relative, source_type, text, file, captioner)
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the run
            report.errors.append((relative, f"{type(exc).__name__}: {exc}"))
            continue
        if not document.chunks:
            seen.discard(relative)
            report.skipped += 1
            continue
        if "services" not in document.metadata and (services := infer_services(relative)):
            document.metadata["services"] = services
        if extra_metadata:
            document.metadata.update(extra_metadata)
        vectors = embedder.embed([chunk.text for chunk in document.chunks])
        report.chunks += store.replace_document(source, document, digest, vectors)
        report.documents[source_type.value] = report.documents.get(source_type.value, 0) + 1

    if prune and root.is_dir():
        # Only prune when this source was last ingested from the same folder; otherwise two
        # folders sharing a source name would delete each other's documents.
        root_key = f"source_root:{source}"
        root_hash = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
        previous = store.get_meta(root_key)
        if previous in (None, root_hash):
            for stale in sorted(store.document_paths(source) - seen):
                report.removed += int(store.delete_document(source, stale))
            store.set_meta(root_key, root_hash)
        else:
            report.warnings.append(
                f"Source '{source}' was previously ingested from a different folder, so documents "
                "missing from this folder were not removed. Use a distinct --source per folder."
            )
    return report


def ingest_git(
    store: Store,
    embedder: Embedder,
    url: str,
    cache_dir: Path,
    *,
    ref: str | None = None,
    source: str | None = None,
    **options: Any,
) -> IngestReport:
    """Shallow-clone a repository and index it. The commit SHA is stored with every document."""
    checkout, commit = fetch_repo(url, cache_dir, ref)
    report = ingest_path(
        store,
        embedder,
        checkout,
        source=source or repo_name(url),
        extra_metadata={"commit": commit},
        **options,
    )
    report.commit = commit
    return report
