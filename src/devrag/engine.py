"""One object that wires the pieces together for the CLI, the HTTP API and library use."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .answer import Answer, AnswerEngine
from .config import Settings
from .embeddings import Embedder, get_embedder
from .ingest import IngestReport, ingest_git, ingest_path, is_git_url
from .llm import LLMClient, LLMError, VisionCaptioner, build_llm
from .models import SearchFilters, SearchHit, SourceType
from .modes import Brief, onboard, troubleshoot
from .retrieval import Retriever
from .store import Store

_AUTO = object()


class DevRag:
    """Open an index and expose ingest, search, ask, troubleshoot and onboard.

    >>> rag = DevRag(Settings(db_path=Path("index.db")))
    >>> rag.ingest("examples/corpus")
    >>> print(rag.ask("How do I roll back a checkout deploy?").text)
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        llm: LLMClient | None | object = _AUTO,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.store = Store(self.settings.db_path)
        self.embedder = embedder or get_embedder(self.settings.embedder)
        self.llm: LLMClient | None = build_llm(self.settings) if llm is _AUTO else llm  # type: ignore[assignment]
        self.retriever = Retriever(self.store, self.embedder)
        self.answers = AnswerEngine(self.retriever, self.llm)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> DevRag:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ingest(
        self,
        target: str | Path,
        *,
        source: str | None = None,
        forced_type: SourceType | None = None,
        ref: str | None = None,
        caption_images: bool = False,
        prune: bool = True,
    ) -> IngestReport:
        """Index a local file/folder or a git URL."""
        captioner = None
        if caption_images:
            if not hasattr(self.llm, "describe_image"):
                raise LLMError(
                    "Captioning image diagrams needs Claude or Gemini. Install the 'llm' or "
                    "'gemini' extra and set ANTHROPIC_API_KEY or GEMINI_API_KEY."
                )
            captioner = VisionCaptioner(self.llm)  # type: ignore[arg-type]
        options: dict[str, Any] = {
            "source": source,
            "forced_type": forced_type,
            "captioner": captioner,
            "prune": prune,
            "max_file_bytes": self.settings.max_file_bytes,
        }
        if isinstance(target, str) and is_git_url(target):
            return ingest_git(
                self.store, self.embedder, target, self.settings.cache_dir, ref=ref, **options
            )
        return ingest_path(self.store, self.embedder, Path(target), **options)

    def search(
        self, query: str, k: int = 8, filters: SearchFilters | None = None, mode: str = "hybrid"
    ) -> list[SearchHit]:
        return self.retriever.search(query, k=k, filters=filters, mode=mode)

    def ask(
        self, question: str, k: int = 8, filters: SearchFilters | None = None, use_llm: bool = True
    ) -> Answer:
        return self.answers.ask(question, k=k, filters=filters, use_llm=use_llm)

    def troubleshoot(
        self, problem: str, filters: SearchFilters | None = None, use_llm: bool = True
    ) -> Brief:
        return troubleshoot(self.answers, problem, filters, use_llm)

    def onboard(
        self, topic: str = "", filters: SearchFilters | None = None, use_llm: bool = True
    ) -> Brief:
        return onboard(self.answers, topic, filters, use_llm)

    def stats(self) -> dict[str, Any]:
        stats = self.store.stats()
        stats["answer_mode"] = f"llm ({self.llm.model})" if self.llm else "extractive"
        return stats
