"""HTTP API and command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from devrag.api import create_app
from devrag.cli import main
from devrag.config import Settings
from devrag.engine import DevRag

from .conftest import CORPUS, EVAL_FILE


@pytest.fixture
def client(rag: DevRag) -> TestClient:
    with TestClient(create_app(rag.settings, rag)) as test_client:
        yield test_client


def test_api_health_stats_and_docs(client: TestClient):
    assert client.get("/health").json()["status"] == "ok"
    stats = client.get("/stats").json()
    assert stats["total_documents"] == 25 and set(stats["chunks"]) == {
        "docs",
        "code",
        "incident",
        "diagram",
    }
    assert client.get("/openapi.json").status_code == 200


def test_api_search_ask_troubleshoot_onboard(client: TestClient):
    search = client.post(
        "/search", json={"query": "PoolTimeoutError", "types": ["code"], "k": 3}
    ).json()
    assert search["results"][0]["citation"] == "corpus:services/checkout-api/db.py#L11-L12"
    assert all(r["source_type"] == "code" for r in search["results"])

    answer = client.post("/ask", json={"question": "Why were customers charged twice?"}).json()
    assert answer["mode"] == "extractive"
    assert answer["citations"][0]["path"] == "incidents/2026-05-02-duplicate-charges.md"

    trouble = client.post(
        "/troubleshoot",
        json={"text": "PoolTimeoutError: timed out waiting for a database connection"},
    ).json()
    assert trouble["incidents"][0]["incident_id"] == "INC-1042"
    assert set(trouble["sections"]) == {"incidents", "docs", "code", "diagrams"}

    brief = client.post("/onboard", json={"topic": "Inventory Service"}).json()
    assert brief["kind"] == "onboard" and brief["sections"]["code"][0]["path"].startswith(
        "services/inventory-service/"
    )


def test_api_validates_input(client: TestClient):
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "k": 0}).status_code == 422
    assert client.post("/search", json={"query": "x", "types": ["video"]}).status_code == 422
    assert client.post("/search", json={"query": "x", "mode": "fuzzy"}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
    assert client.post("/troubleshoot", json={"text": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 4001}).status_code == 422


def test_api_ingest_is_off_by_default_and_confined_to_allowed_roots(rag: DevRag, tmp_path: Path):
    with TestClient(create_app(rag.settings, rag)) as closed:
        assert closed.post("/ingest", json={"path": str(CORPUS)}).status_code == 403

    allowed = tmp_path / "allowed"
    (allowed / "docs").mkdir(parents=True)
    (allowed / "docs" / "note.md").write_text(
        "# Note\n\nThe zebra cluster runs in eu-north.\n", encoding="utf-8"
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    settings = Settings(
        db_path=tmp_path / "api.db", llm="off", api_ingest_roots=(allowed.resolve(),)
    )
    with (
        DevRag(settings, llm=None) as engine,
        TestClient(create_app(settings, engine)) as open_client,
    ):
        assert open_client.post("/ingest", json={"path": str(outside)}).status_code == 403
        assert (
            open_client.post("/ingest", json={"path": str(allowed / ".." / "outside")}).status_code
            == 403
        )
        assert (
            open_client.post("/ingest", json={"path": str(allowed / "missing")}).status_code == 404
        )
        report = open_client.post("/ingest", json={"path": str(allowed), "source": "notes"}).json()
        assert report["indexed"] == 1 and report["source"] == "notes"
        found = open_client.post("/search", json={"query": "zebra cluster"}).json()["results"]
        assert found[0]["path"] == "docs/note.md"


def test_api_key_is_enforced_when_configured(rag: DevRag):
    settings = Settings(db_path=rag.settings.db_path, llm="off", api_key="s3cret-test-key")
    with TestClient(create_app(settings, rag)) as locked:
        assert locked.get("/health").status_code == 200
        assert locked.get("/stats").status_code == 401
        assert locked.get("/stats", headers={"X-API-Key": "wrong"}).status_code == 401
        assert locked.get("/stats", headers={"X-API-Key": "s3cret-test-key"}).status_code == 200
        assert (
            locked.get("/stats", headers={"Authorization": "Bearer s3cret-test-key"}).status_code
            == 200
        )
        assert locked.post("/search", json={"query": "kafka"}).status_code == 401


# ------------------------------------------------------------------------- CLI


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("DEVRAG_LLM", "off")
    database = str(tmp_path / "cli.db")

    def run(*args: str) -> tuple[int, str, str]:
        code = main(["--db", database, *args])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


def test_cli_end_to_end(cli, tmp_path: Path):
    code, out, _ = cli("ingest", str(CORPUS))
    assert code == 0 and "indexed 7 code, 4 diagram, 9 docs, 5 incident" in out
    code, out, _ = cli("ingest", str(CORPUS))
    assert code == 0 and "25 unchanged" in out

    code, out, _ = cli("stats")
    assert "Documents: 25" in out and "Answers: extractive" in out

    code, out, _ = cli("search", "retryWithBackoff", "-t", "code", "-k", "2")
    assert out.startswith("1. corpus:services/notification-worker/retry.ts#L")

    code, out, _ = cli("search", "PoolTimeoutError", "--json")
    assert json.loads(out)[0]["path"]

    code, out, _ = cli("ask", "How do I roll back a bad checkout deploy?")
    assert code == 0 and "acmectl rollback checkout-api" in out and "(mode: extractive" in out

    trace = tmp_path / "trace.txt"
    trace.write_text(
        "db.PoolTimeoutError: timed out waiting for a database connection\n", encoding="utf-8"
    )
    code, out, _ = cli("troubleshoot", "--file", str(trace))
    assert code == 0 and out.startswith("Closest past incident: INC-1042")
    code, out, _ = cli("troubleshoot", "webhook signature mismatch", "--json")
    assert json.loads(out)["incidents"][0]["incident_id"] == "INC-1131"

    code, out, _ = cli("onboard", "Checkout API")
    assert code == 0 and "Onboarding brief: Checkout API" in out

    code, out, _ = cli("eval", str(EVAL_FILE), "--min-hit-rate", "0.9")
    assert code == 0 and "hit@5" in out
    code, _, _ = cli("eval", str(EVAL_FILE), "--min-hit-rate", "1.01")
    assert code == 1

    code, out, _ = cli("remove", "corpus")
    assert code == 0 and "Removed 25 documents" in out
    code, out, _ = cli("ask", "anything at all")
    assert "No indexed content matches" in out


def test_cli_reports_errors_cleanly(cli, tmp_path: Path):
    code, _, err = cli("ingest", str(tmp_path / "does-not-exist"))
    assert code == 2 and err.startswith("error: Nothing to ingest")
    code, _, err = cli("remove", "no-such-source")
    assert code == 1
    code, _, err = cli("ingest", str(CORPUS), "--caption-images")
    assert code == 2 and "needs Claude" in err
    bad = tmp_path / "cases.yaml"
    bad.write_text("not: a list\n", encoding="utf-8")
    code, _, err = cli("eval", str(bad))
    assert code == 2 and "YAML list" in err
    with pytest.raises(SystemExit):
        main(["search"])
