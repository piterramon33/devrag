"""Answers, troubleshooting and onboarding, with and without an LLM."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from devrag.answer import SYSTEM_PROMPT, AnswerEngine
from devrag.config import Settings
from devrag.engine import DevRag
from devrag.llm import ClaudeClient, LLMError, build_llm
from devrag.models import SearchFilters, SourceType
from devrag.modes import build_query, extract_signals, onboard, troubleshoot

from .conftest import FakeLLM

TRACE = """2026-11-25T14:07:31.221Z ERROR checkout-api request_id=7f3e2a10-55aa-4c1e-9d0b-1f2e3d4c5b6a POST /orders failed
Traceback (most recent call last):
  File "/app/services/checkout-api/app.py", line 31, in create_order
    with pool.connection() as connection, connection.transaction():
  File "/app/services/checkout-api/db.py", line 27, in acquire
    raise PoolTimeoutError("timed out waiting for a database connection") from None
db.PoolTimeoutError: timed out waiting for a database connection
"""


def test_extractive_answer_cites_files_and_carries_incident_facts(rag: DevRag):
    answer = rag.ask("Why were customers charged twice and how was it fixed?", k=4)
    assert answer.mode == "extractive" and answer.model is None
    assert answer.confidence == "high"
    top = answer.citations[0]
    assert top.hit.path == "incidents/2026-05-02-duplicate-charges.md"
    assert top.hit.citation.startswith("corpus:incidents/2026-05-02-duplicate-charges.md#L")
    assert "[1] corpus:incidents/2026-05-02-duplicate-charges.md" in answer.text
    assert "Root cause: A refactor of `PayGateClient.authorise`" in answer.text
    assert "Resolution: The idempotency key is now created once" in answer.text
    # Sentences are not cut at hard line wraps.
    assert "All duplicate charges were refunded within 24 hours." in answer.text
    payload = answer.to_dict()
    assert payload["citations"][0]["start_line"] > 0 and payload["mode"] == "extractive"


def test_no_match_says_so_instead_of_guessing(rag: DevRag, empty_rag: DevRag):
    for engine in (rag, empty_rag):
        answer = engine.ask("zzz qqq xylophone sourdough")
        assert answer.mode == "none" and answer.confidence == "none"
        assert answer.citations == []
        assert "No indexed content matches" in answer.text


def test_llm_answer_receives_numbered_sources_and_the_question(rag: DevRag):
    llm = FakeLLM("Use `acmectl rollback checkout-api` [1].")
    answer = AnswerEngine(rag.retriever, llm).ask("How do I roll back a bad checkout deploy?")
    assert answer.mode == "llm" and answer.model == "fake-model"
    assert answer.text == "Use `acmectl rollback checkout-api` [1]."
    ((system, user),) = llm.calls
    assert system == SYSTEM_PROMPT
    assert '<source id="1" type=' in user and 'location="corpus:' in user
    assert user.rstrip().endswith("Question: How do I roll back a bad checkout deploy?")
    assert "acmectl rollback checkout-api" in user
    assert len(answer.citations) == user.count("<source id=")


def test_llm_failure_falls_back_to_extractive_with_a_warning(rag: DevRag):
    answer = AnswerEngine(rag.retriever, FakeLLM(fail=True)).ask(
        "How do I roll back a bad checkout deploy?"
    )
    assert answer.mode == "extractive"
    assert answer.citations
    assert any("rate limit" in w and "extractive" in w for w in answer.warnings)


def test_llm_truncation_is_flagged_and_use_llm_false_skips_the_model(rag: DevRag):
    llm = FakeLLM(truncated=True)
    engine = AnswerEngine(rag.retriever, llm)
    assert any("length limit" in w for w in engine.ask("checkout latency").warnings)
    calls = len(llm.calls)
    assert engine.ask("checkout latency", use_llm=False).mode == "extractive"
    assert len(llm.calls) == calls


def test_signal_extraction_from_a_stack_trace():
    signals = extract_signals(TRACE)
    assert signals.exceptions == ["PoolTimeoutError"]
    assert signals.files == ["app.py", "db.py"]
    assert signals.functions == ["create_order", "acquire"]
    assert signals.codes == []  # the log level "ERROR" is not an error code
    query = build_query(TRACE, signals)
    assert "PoolTimeoutError" in query and "create_order" in query
    assert "7f3e2a10" not in query and "2026-11-25T14" not in query, "ids and timestamps are noise"

    java = extract_signals(
        "java.net.ConnectException: ECONNREFUSED\n\tat com.acme.PaymentClient.charge(PaymentClient.java:142)"
    )
    assert java.files == ["PaymentClient.java"] and java.functions == ["charge"]
    assert "ECONNREFUSED" in java.codes
    assert (
        build_query("checkout is slow", extract_signals("checkout is slow")) == "checkout is slow"
    )


def test_troubleshoot_matches_the_past_incident_and_points_at_the_code(rag: DevRag):
    brief = rag.troubleshoot(TRACE)
    assert brief.mode == "extractive"
    incidents = brief.details["incidents"]
    assert incidents[0]["incident_id"] == "INC-1042" and incidents[0]["strong_match"]
    assert [i["incident_id"] for i in incidents if i["strong_match"]] == ["INC-1042"]
    assert brief.text.startswith("Closest past incident: INC-1042: Checkout timeouts")
    assert (
        "Root cause: Version 2.31.0 called PayGate while holding a database connection."
        in brief.text
    )
    assert "acmectl rollback checkout-api" in brief.text
    code = [c.hit for c in brief.sections["code"]]
    assert code[0].section == "create_order", "the function named in the trace comes first"
    assert {h.path for h in code} == {"services/checkout-api/app.py", "services/checkout-api/db.py"}
    assert any(c.hit.path == "docs/runbook-checkout-latency.md" for c in brief.sections["docs"])
    numbers = [c.n for c in brief.citations]
    assert numbers == list(range(1, len(numbers) + 1))
    assert brief.to_dict()["signals"]["exceptions"] == ["PoolTimeoutError"]


def test_troubleshoot_without_a_similar_incident_and_with_empty_input(
    rag: DevRag, empty_rag: DevRag
):
    brief = rag.troubleshoot(
        "TypeError: cannot read properties of undefined in the product carousel"
    )
    assert not any(i["strong_match"] for i in brief.details["incidents"])
    assert (
        "No past incident closely matches" in brief.text
        or "Nothing in the index matches" in brief.text
    )
    assert "Nothing in the index matches" in empty_rag.troubleshoot("PoolTimeoutError").text
    with pytest.raises(ValueError):
        rag.troubleshoot("   ")


def test_type_filter_limits_troubleshoot_and_onboard_sections(rag: DevRag):
    only_code = rag.troubleshoot(TRACE, SearchFilters([SourceType.CODE]))
    assert only_code.sections["code"]
    assert not (
        only_code.sections["incidents"]
        or only_code.sections["docs"]
        or only_code.sections["diagrams"]
    )
    assert "past incident" not in only_code.text, "incidents were not searched, so say nothing"
    assert only_code.text.startswith("Code to inspect:")

    brief = rag.onboard("Checkout API", SearchFilters([SourceType.DOCS, SourceType.DIAGRAM]))
    assert brief.sections["docs"] and brief.sections["diagrams"]
    assert not (brief.sections["code"] or brief.sections["incidents"])
    assert "Key code" not in brief.text


def test_troubleshoot_with_llm_sends_the_problem_and_all_source_types(rag: DevRag):
    llm = FakeLLM("This matches INC-1042 [1].")
    brief = troubleshoot(AnswerEngine(rag.retriever, llm), TRACE)
    assert brief.mode == "llm" and brief.text == "This matches INC-1042 [1]."
    user = llm.calls[0][1]
    assert "<problem>" in user and "PoolTimeoutError" in user
    for kind in ("incident", "docs", "code", "diagram"):
        assert f'type="{kind}"' in user
    assert "[From this incident's record] Root cause:" in user


def test_onboarding_brief_is_scoped_to_the_service(rag: DevRag):
    brief = rag.onboard("Notification Worker")
    assert brief.text.startswith("Onboarding brief: Notification Worker")
    for heading in (
        "Start here",
        "How it fits together",
        "Key code",
        "Past incidents worth knowing",
    ):
        assert heading in brief.text
    assert {c.hit.path for c in brief.sections["code"]} == {
        "services/notification-worker/consumer.ts", "services/notification-worker/retry.ts"}  # fmt: skip
    assert [c.hit.doc_metadata["incident_id"] for c in brief.sections["incidents"]] == ["INC-1150"]
    assert any(
        c.hit.metadata.get("component", "").startswith("Notification Worker")
        for c in brief.sections["diagrams"]
    )
    assert "Notification Worker depends on (calls or sends to): Mail relay" in brief.text


def test_onboarding_for_whole_codebase_unknown_topic_and_llm(rag: DevRag, empty_rag: DevRag):
    assert rag.onboard().text.startswith("Onboarding brief: this codebase")
    assert empty_rag.onboard("billing").mode == "none"
    llm = FakeLLM("Checkout API owns orders [1].")
    brief = onboard(AnswerEngine(rag.retriever, llm), "Checkout API")
    assert brief.mode == "llm"
    assert 'onboarding brief about "Checkout API"' in llm.calls[0][1]


# --------------------------------------------------------------- Claude client


class StubStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class StubMessages:
    def __init__(self, message):
        self.message = message
        self.requests: list[dict] = []

    def stream(self, **request):
        self.requests.append(request)
        return StubStream(self.message)


def stub_client(stop_reason: str = "end_turn", text: str = "An answer [1]."):
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text=text),
    ]
    message = SimpleNamespace(stop_reason=stop_reason, content=content)
    plain, beta = StubMessages(message), StubMessages(message)
    return SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta)), plain, beta


def test_claude_client_request_shape():
    pytest.importorskip("anthropic")
    client, plain, beta = stub_client()
    completion = ClaudeClient("claude-opus-5-5", effort="high", client=client).complete(
        "system text", "user text"
    )
    assert completion.text == "An answer [1]." and not completion.truncated
    (request,) = beta.requests
    assert not plain.requests
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == "system text"
    assert request["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "user text"}]}
    ]
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "high"}
    assert request["fallbacks"] == "default" and request["betas"] == [
        "server-side-fallback-2026-07-01"
    ]
    assert "temperature" not in request

    client, plain, beta = stub_client()
    ClaudeClient("claude-opus-5-5", refusal_fallback=False, client=client).complete("s", "u")
    assert plain.requests and not beta.requests
    assert "fallbacks" not in plain.requests[0]


def test_claude_client_refusal_and_truncation():
    pytest.importorskip("anthropic")
    client, _, _ = stub_client(stop_reason="refusal")
    with pytest.raises(LLMError, match="declined"):
        ClaudeClient("claude-opus-5-5", client=client).complete("s", "u")
    client, _, _ = stub_client(stop_reason="max_tokens")
    assert ClaudeClient("claude-opus-5-5", client=client).complete("s", "u").truncated
    client, _, _ = stub_client(text="   ")
    with pytest.raises(LLMError, match="no text"):
        ClaudeClient("claude-opus-5-5", client=client).complete("s", "u")


def test_build_llm_respects_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert build_llm(Settings(llm="off")) is None
    assert build_llm(Settings(llm="auto")) is None, "auto stays extractive without credentials"
    with pytest.raises(ValueError):
        build_llm(Settings(llm="gpt"))
