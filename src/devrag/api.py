"""HTTP API (FastAPI). Start it with ``devrag serve``; docs are served at ``/docs``.

Two deliberate restrictions:

* If ``DEVRAG_API_KEY`` is set, every route except ``/health`` requires it as
  a bearer token or ``X-API-Key`` header.
* ``POST /ingest`` reads the server's filesystem, so it is disabled unless
  ``DEVRAG_API_INGEST_ROOTS`` lists the folders it may read, and it never
  fetches git URLs. Use the CLI for those.
"""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .engine import DevRag
from .llm import LLMError
from .models import SearchFilters, SourceType
from .store import EmbedderMismatchError

SourceTypeName = Literal["docs", "code", "incident", "diagram"]


class FilterFields(BaseModel):
    types: list[SourceTypeName] = Field(
        default_factory=list, description="Restrict to these source types."
    )
    sources: list[str] = Field(default_factory=list, description="Restrict to these corpus names.")
    path_prefix: str = Field("", max_length=500)
    service: str = Field("", max_length=200)

    def filters(self) -> SearchFilters | None:
        filters = SearchFilters(
            [SourceType(t) for t in self.types], self.sources, self.path_prefix, self.service
        )
        return None if filters.is_empty() else filters


class SearchRequest(FilterFields):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(8, ge=1, le=50)
    mode: Literal["hybrid", "keyword", "vector"] = "hybrid"


class AskRequest(FilterFields):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(8, ge=1, le=50)
    use_llm: bool = True


class TroubleshootRequest(FilterFields):
    text: str = Field(
        min_length=1, max_length=50_000, description="Error message, log excerpt or stack trace."
    )
    use_llm: bool = True


class OnboardRequest(FilterFields):
    topic: str = Field(
        "", max_length=500, description="Service or topic. Empty means the whole codebase."
    )
    use_llm: bool = True


class IngestRequest(BaseModel):
    path: str = Field(
        min_length=1, max_length=2000, description="Folder or file under an allowed ingest root."
    )
    source: str | None = Field(None, max_length=200)
    type: SourceTypeName | None = None
    prune: bool = True


def create_app(settings: Settings | None = None, rag: DevRag | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.rag = rag or DevRag(settings)
        try:
            yield
        finally:
            if rag is None:
                app.state.rag.close()

    app = FastAPI(
        title="devrag",
        version=__version__,
        description="Contextual answers over docs, code, architecture diagrams and incident reports.",
        lifespan=lifespan,
    )

    def authorise(
        authorization: str | None = Header(None), x_api_key: str | None = Header(None)
    ) -> None:
        expected = settings.api_key
        if not expected:
            return
        supplied = x_api_key or ""
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="Missing or invalid API key.")

    def engine(request: Request) -> DevRag:
        return request.app.state.rag

    guarded = [Depends(authorise)]

    @app.exception_handler(EmbedderMismatchError)
    async def _mismatch(_: Request, exc: EmbedderMismatchError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/stats", dependencies=guarded)
    def stats(rag: DevRag = Depends(engine)) -> dict[str, Any]:
        return rag.stats()

    @app.post("/search", dependencies=guarded)
    def search(body: SearchRequest, rag: DevRag = Depends(engine)) -> dict[str, Any]:
        hits = rag.search(body.query, k=body.k, filters=body.filters(), mode=body.mode)
        return {"query": body.query, "results": [hit.to_dict() for hit in hits]}

    @app.post("/ask", dependencies=guarded)
    def ask(body: AskRequest, rag: DevRag = Depends(engine)) -> dict[str, Any]:
        return rag.ask(
            body.question, k=body.k, filters=body.filters(), use_llm=body.use_llm
        ).to_dict()

    @app.post("/troubleshoot", dependencies=guarded)
    def troubleshoot(body: TroubleshootRequest, rag: DevRag = Depends(engine)) -> dict[str, Any]:
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="The problem text is empty.")
        return rag.troubleshoot(body.text, body.filters(), use_llm=body.use_llm).to_dict()

    @app.post("/onboard", dependencies=guarded)
    def onboard(body: OnboardRequest, rag: DevRag = Depends(engine)) -> dict[str, Any]:
        return rag.onboard(body.topic, body.filters(), use_llm=body.use_llm).to_dict()

    @app.post("/ingest", dependencies=guarded)
    def ingest(body: IngestRequest, rag: DevRag = Depends(engine)) -> dict[str, Any]:
        if not settings.api_ingest_roots:
            raise HTTPException(
                status_code=403,
                detail="Ingest over HTTP is disabled. Set DEVRAG_API_INGEST_ROOTS, or use the CLI.",
            )
        target = Path(body.path).expanduser().resolve()
        if not any(target == root or root in target.parents for root in settings.api_ingest_roots):
            raise HTTPException(
                status_code=403, detail="That path is outside the allowed ingest roots."
            )
        if not target.exists():
            raise HTTPException(status_code=404, detail="Nothing exists at that path.")
        forced = SourceType(body.type) if body.type else None
        try:
            report = rag.ingest(target, source=body.source, forced_type=forced, prune=body.prune)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return report.to_dict()

    return app
