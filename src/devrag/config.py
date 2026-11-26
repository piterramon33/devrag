"""Runtime settings, read from environment variables.

Nothing here is secret: credentials for Claude are resolved by the Anthropic
SDK itself (``ANTHROPIC_API_KEY`` and friends) and never stored by devrag.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
# Seconds to wait for one Gemini response before falling back to an extractive answer.
DEFAULT_GEMINI_TIMEOUT = 300.0
DEFAULT_DB = Path(".devrag") / "index.db"


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: Path = DEFAULT_DB
    cache_dir: Path = Path(".devrag") / "repos"
    # "hashing" (default, offline) or "fastembed[:model-name]".
    embedder: str = "hashing"
    # "auto": use Claude or Gemini, whichever has credentials in the environment.
    # "claude" / "gemini": always try that provider. "off": never call a model.
    llm: str = "auto"
    # None means the chosen provider's default (DEFAULT_MODEL or DEFAULT_GEMINI_MODEL).
    model: str | None = None
    effort: str = "medium"
    refusal_fallback: bool = True
    gemini_timeout: float = DEFAULT_GEMINI_TIMEOUT
    max_file_bytes: int = 1_000_000
    # HTTP API only.
    api_key: str | None = None
    api_ingest_roots: tuple[Path, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> Settings:
        roots = tuple(
            Path(p).expanduser().resolve()
            for p in os.environ.get("DEVRAG_API_INGEST_ROOTS", "").split(os.pathsep)
            if p.strip()
        )
        return cls(
            db_path=Path(os.environ.get("DEVRAG_DB", str(DEFAULT_DB))),
            cache_dir=Path(os.environ.get("DEVRAG_CACHE_DIR", str(Path(".devrag") / "repos"))),
            embedder=os.environ.get("DEVRAG_EMBEDDER", "hashing"),
            llm=os.environ.get("DEVRAG_LLM", "auto").strip().lower(),
            model=os.environ.get("DEVRAG_MODEL", "").strip() or None,
            effort=os.environ.get("DEVRAG_EFFORT", "medium"),
            refusal_fallback=_flag("DEVRAG_REFUSAL_FALLBACK", True),
            gemini_timeout=float(
                os.environ.get("DEVRAG_GEMINI_TIMEOUT", "").strip() or DEFAULT_GEMINI_TIMEOUT
            ),
            max_file_bytes=int(os.environ.get("DEVRAG_MAX_FILE_BYTES", "1000000")),
            api_key=os.environ.get("DEVRAG_API_KEY") or None,
            api_ingest_roots=roots,
        )

    def with_overrides(self, **changes: object) -> Settings:
        return replace(self, **{k: v for k, v in changes.items() if v is not None})
