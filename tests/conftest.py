from __future__ import annotations

from pathlib import Path

import pytest

from devrag.config import Settings
from devrag.engine import DevRag
from devrag.llm import Completion, LLMError

CORPUS = Path(__file__).resolve().parent.parent / "examples" / "corpus"
EVAL_FILE = CORPUS.parent / "eval.yaml"


class FakeLLM:
    """Stands in for Claude: records the prompt and returns a canned answer."""

    model = "fake-model"

    def __init__(
        self, reply: str = "Generated answer [1].", fail: bool = False, truncated: bool = False
    ) -> None:
        self.reply = reply
        self.fail = fail
        self.truncated = truncated
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Completion:
        self.calls.append((system, user))
        if self.fail:
            raise LLMError("Claude rate limit reached. Try again shortly.")
        return Completion(self.reply, self.truncated)


@pytest.fixture(scope="session")
def rag(tmp_path_factory: pytest.TempPathFactory) -> DevRag:
    """The sample corpus, indexed once for the whole test session, with no LLM."""
    settings = Settings(db_path=tmp_path_factory.mktemp("index") / "index.db", llm="off")
    engine = DevRag(settings, llm=None)
    report = engine.ingest(CORPUS)
    assert not report.errors, report.errors
    yield engine
    engine.close()


@pytest.fixture
def empty_rag(tmp_path: Path) -> DevRag:
    settings = Settings(db_path=tmp_path / "index.db", cache_dir=tmp_path / "repos", llm="off")
    engine = DevRag(settings, llm=None)
    yield engine
    engine.close()
