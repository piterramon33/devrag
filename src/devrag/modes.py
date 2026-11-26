"""Task-shaped workflows on top of retrieval: troubleshooting and onboarding.

A plain question-and-answer box makes the user do the work of knowing what
to ask. These two modes encode the questions an engineer actually has:

* **Troubleshooting**: "here is an error or a stack trace; has this happened
  before, what caused it, and where do I look?" Signals are pulled out of the
  error text, then past incidents, runbooks, code and diagrams are searched
  separately so one noisy source type cannot crowd out the others.
* **Onboarding**: "I am new to this service; what should I read, how does it
  fit into the system, and what has gone wrong with it before?"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .answer import AnswerEngine, Citation, excerpt, number_hits, term_set
from .models import SearchFilters, SearchHit, SourceType
from .textutil import content_terms, truncate

_EXCEPTION = re.compile(
    r"\b[A-Za-z_][\w.]*(?:Error|Exception|Timeout|Failure|Fault|Refused|Exhausted|Violation)\b"
)
_ERROR_CODE = re.compile(
    r"\b(?:E(?:CONN|ADDR|HOST|NET|PIPE|TIMEDOUT|ACCES|PERM|NOENT|EXIST|MFILE|NOMEM|AGAIN|PROTO)[A-Z]*|"
    r"SQLSTATE\s*\w+|ORA-\d+|HTTP\s*[45]\d\d|status(?:\s+code)?\s*[45]\d\d)\b"
)
_PYTHON_FRAME = re.compile(r'File "([^"]+)", line (\d+)(?:, in (\w+))?')
_JAVA_FRAME = re.compile(r"\bat\s+([\w.$]+)\(([\w.]+):(\d+)\)")
_JS_FRAME = re.compile(r"\bat\s+(?:async\s+)?([\w.$<>]+)\s+\(")
_FILE_LINE = re.compile(
    r"([\w./\\-]+\.(?:py|js|jsx|ts|tsx|go|java|kt|rb|rs|cs|php|scala|swift)):(\d+)"
)
_PROBLEM_WORDS = re.compile(
    r"error|exception|fail|timeout|timed out|refused|panic|fatal|denied|unavailable", re.I
)
_NOISE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ][\d:.,]+(?:Z|[+-]\d{2}:?\d{2})?|\b0x[0-9a-fA-F]+\b|"
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)


@dataclass
class Signals:
    exceptions: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "exceptions": self.exceptions,
            "codes": self.codes,
            "files": self.files,
            "functions": self.functions,
            "messages": self.messages,
        }


def _unique(values: list[str], limit: int) -> list[str]:
    return list(dict.fromkeys(v for v in values if v))[:limit]


def extract_signals(text: str) -> Signals:
    """Pull the searchable facts out of an error message, log excerpt or stack trace."""
    files: list[str] = []
    functions: list[str] = []
    for path, _line, function in _PYTHON_FRAME.findall(text):
        files.append(PurePosixPath(path.replace("\\", "/")).name)
        functions.append(function)
    for qualified, file, _line in _JAVA_FRAME.findall(text):
        files.append(file)
        functions.append(qualified.rsplit(".", 1)[-1])
    functions.extend(name.rsplit(".", 1)[-1] for name in _JS_FRAME.findall(text))
    files.extend(
        PurePosixPath(path.replace("\\", "/")).name for path, _ in _FILE_LINE.findall(text)
    )

    lines = [_NOISE.sub(" ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    flagged = [
        line
        for line in lines
        if _PROBLEM_WORDS.search(line) and not line.startswith(("at ", "File "))
    ]
    messages = flagged[:2] + flagged[-2:] if flagged else lines[:2]
    return Signals(
        exceptions=_unique([m.rsplit(".", 1)[-1] for m in _EXCEPTION.findall(text)], 6),
        codes=_unique([re.sub(r"\s+", " ", c) for c in _ERROR_CODE.findall(text)], 6),
        files=_unique(files, 8),
        functions=_unique(
            [f for f in functions if f not in {"<module>", "<anonymous>", "main"}], 8
        ),
        messages=_unique([truncate(m, 220) for m in messages], 4),
    )


def build_query(text: str, signals: Signals) -> str:
    stripped = " ".join(text.split())
    if len(stripped) <= 300 and "\n" not in text.strip():
        return stripped
    parts = [*signals.messages, *signals.exceptions, *signals.codes, *signals.functions]
    parts.extend(PurePosixPath(f).stem for f in signals.files)
    return truncate(" ".join(parts), 700) or truncate(stripped, 700)


@dataclass
class Brief:
    """The result of a troubleshooting or onboarding run."""

    kind: str
    subject: str
    text: str
    sections: dict[str, list[Citation]]
    mode: str = "extractive"
    model: str | None = None
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def citations(self) -> list[Citation]:
        return [c for group in self.sections.values() for c in group]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "answer": self.text,
            "mode": self.mode,
            "model": self.model,
            "warnings": self.warnings,
            **self.details,
            "sections": {
                name: [c.to_dict() for c in group] for name, group in self.sections.items()
            },
        }


def _typed(filters: SearchFilters | None, source_type: SourceType) -> SearchFilters:
    base = filters or SearchFilters()
    return SearchFilters([source_type], list(base.sources), base.path_prefix, base.service)


def _gather(
    engine: AnswerEngine,
    plan: list[tuple[str, SourceType, str, int, int]],
    filters: SearchFilters | None,
) -> dict[str, list[SearchHit]]:
    """Run one search per ``(section, type, query, k, per_document)`` entry of the plan.

    If the caller restricted the source types (``--type incident``), sections of other
    types are left empty instead of being searched anyway.
    """
    wanted = set(filters.source_types) if filters else set()
    found: dict[str, list[SearchHit]] = {}
    for name, source_type, query, k, per_doc in plan:
        if wanted and source_type not in wanted:
            found[name] = []
            continue
        found[name] = engine.retriever.search(
            query, k=k, filters=_typed(filters, source_type), per_document=per_doc
        )
    return found


def _number_sections(found: dict[str, list[SearchHit]], query: str) -> dict[str, list[Citation]]:
    sections: dict[str, list[Citation]] = {}
    counter = 1
    for name, hits in found.items():
        sections[name] = number_hits(hits, query, start=counter)
        counter += len(hits)
    return sections


def _is_strong_match(hit: SearchHit, signals: Signals, wanted: set[str]) -> bool:
    """Does this incident really resemble the problem, or is it merely the nearest neighbour?

    When the problem names an exception or error code, the incident must mention one of
    them. Otherwise it must share a meaningful part of the problem's vocabulary.
    """
    meta = hit.doc_metadata
    record = " ".join(
        [hit.text, *(str(meta.get(k, "")) for k in ("summary", "root_cause", "resolution"))]
    )
    terms = term_set(record)
    distinctive = [*signals.exceptions, *signals.codes]
    if distinctive:
        return any(term_set(signal) <= terms for signal in distinctive)
    return hit.keyword_rank is not None and len(wanted & terms) >= max(
        3, (len(wanted) * 35 + 99) // 100
    )


def _incident_entry(citation: Citation, signals: Signals, wanted: set[str]) -> dict[str, Any]:
    hit = citation.hit
    meta = hit.doc_metadata
    return {
        "n": citation.n,
        "incident_id": meta.get("incident_id", ""),
        "title": hit.title,
        "severity": meta.get("severity", ""),
        "date": meta.get("date", ""),
        "services": meta.get("services", []),
        "root_cause": meta.get("root_cause", ""),
        "resolution": meta.get("resolution", ""),
        "citation": hit.citation,
        "strong_match": _is_strong_match(hit, signals, wanted),
    }


def _lead(citation: Citation, query: str, limit: int = 220) -> str:
    """The single sentence of a passage that best matches the query."""
    return excerpt(citation.hit, query, limit, sentences=1)


def _match_service(engine: AnswerEngine, topic: str) -> str:
    """Return the indexed service a topic names ("Notification Worker" -> notification-worker)."""

    def squash(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.lower())

    wanted = squash(topic)
    if not wanted:
        return ""
    return next((s for s in engine.retriever.store.services() if squash(s) == wanted), "")


def troubleshoot(
    engine: AnswerEngine, problem: str, filters: SearchFilters | None = None, use_llm: bool = True
) -> Brief:
    problem = problem.strip()
    if not problem:
        raise ValueError("Describe the problem or paste the error text.")
    signals = extract_signals(problem)
    query = build_query(problem, signals)
    found = _gather(
        engine,
        [
            ("incidents", SourceType.INCIDENT, query, 4, 1),
            ("docs", SourceType.DOCS, query, 3, 2),
            ("code", SourceType.CODE, query, 8, 2),
            ("diagrams", SourceType.DIAGRAM, query, 2, 1),
        ],
        filters,
    )
    # Functions and files named in the stack trace are the best code leads, so they go first.
    traced_files, traced_functions = set(signals.files), set(signals.functions)

    def lead_rank(hit: SearchHit) -> int:
        symbols = set(re.findall(r"\w+", str(hit.metadata.get("symbol") or "")))
        if symbols & traced_functions:
            return 0
        return 1 if PurePosixPath(hit.path).name in traced_files else 2

    found["code"] = sorted(found["code"], key=lead_rank)[:4]
    sections = _number_sections(found, query)
    wanted = term_set(" ".join(content_terms(query)))
    incidents = [_incident_entry(c, signals, wanted) for c in sections["incidents"]]
    details = {"query": query, "signals": signals.to_dict(), "incidents": incidents}

    citations = [c for group in sections.values() for c in group]
    text, warnings = (None, [])
    if use_llm:
        task = (
            "A developer is troubleshooting the problem below. Using only the sources:\n"
            "1. Say whether it matches a past incident. If it does, name the incident, its root "
            "cause and what resolved it.\n"
            "2. Give the most likely cause here and how sure the sources let you be.\n"
            "3. List the next checks or mitigation steps in order, quoting commands and settings "
            "from the runbooks where they exist.\n"
            "4. Point to the code locations worth reading.\n"
            "If nothing in the sources matches, say so.\n\n"
            f"<problem>\n{problem[:6000]}\n</problem>"
        )
        text, warnings = engine.synthesise(task, citations)
    if text is not None:
        return Brief(
            "troubleshoot",
            truncate(problem, 120),
            text,
            sections,
            "llm",
            engine.llm.model,
            warnings,
            details,
        )

    lines: list[str] = []
    strong = [i for i in incidents if i["strong_match"]]
    if strong:
        top = strong[0]
        tags = ", ".join(x for x in (top["severity"], top["date"]) if x)
        lines.append(
            f"Closest past incident: {top['title']}"
            + (f" ({tags})" if tags else "")
            + f" [{top['n']}]"
        )
        if top["root_cause"]:
            lines.append(f"  Root cause: {top['root_cause']}")
        if top["resolution"]:
            lines.append(f"  Resolution: {top['resolution']}")
        if len(strong) > 1:
            lines.append(
                "Also similar: " + "; ".join(f"{i['title']} [{i['n']}]" for i in strong[1:])
            )
    elif citations:
        # Only claim "no matching incident" when incidents were actually searched.
        requested = set(filters.source_types) if filters else set()
        if not requested or SourceType.INCIDENT in requested:
            lines.append("No past incident closely matches this problem.")
    else:
        lines.append(
            "Nothing in the index matches this problem. Check `devrag stats` to see what is indexed."
        )
    for name, heading in (
        ("docs", "Runbooks and docs to check:"),
        ("code", "Code to inspect:"),
        ("diagrams", "Architecture context:"),
    ):
        if sections[name]:
            lines.append(heading)
        for citation in sections[name]:
            hit = citation.hit
            lines.append(f"  [{citation.n}] {hit.citation} - {hit.section or hit.title}")
            if name == "docs" and (note := _lead(citation, query)):
                lines.append(f"      {note}")
    return Brief(
        "troubleshoot",
        truncate(problem, 120),
        "\n".join(lines),
        sections,
        "extractive",
        None,
        warnings,
        details,
    )


def onboard(
    engine: AnswerEngine,
    topic: str = "",
    filters: SearchFilters | None = None,
    use_llm: bool = True,
) -> Brief:
    topic = topic.strip()
    subject = topic or "this codebase"
    query = topic or "overview architecture"
    # When the topic is a known service, its code and incidents are found by that tag
    # rather than by hoping the service name appears in every file.
    base = filters or SearchFilters()
    service = base.service or _match_service(engine, topic)
    scoped = SearchFilters(list(base.source_types), list(base.sources), base.path_prefix, service)
    found = _gather(
        engine,
        [
            (
                "docs",
                SourceType.DOCS,
                f"{topic} overview architecture getting started setup how it works",
                5,
                2,
            ),
            ("diagrams", SourceType.DIAGRAM, topic or "architecture overview services", 3, 1),
        ],
        filters,
    )
    found.update(
        _gather(
            engine,
            [
                ("code", SourceType.CODE, f"{topic} entry point main handler service", 8, 2),
                ("incidents", SourceType.INCIDENT, topic or "incident root cause", 3, 1),
            ],
            scoped,
        )
    )
    # Named symbols make better reading than import blocks and constants.
    found["code"] = sorted(found["code"], key=lambda h: not h.metadata.get("symbol"))[:5]
    sections = _number_sections(found, query)
    citations = [c for group in sections.values() for c in group]
    text, warnings = (None, [])
    if use_llm:
        task = (
            f'Write an onboarding brief about "{subject}" for an engineer who is new to it. Cover, '
            "in this order and only where the sources support it: what it is and what it does; how "
            "it fits into the architecture (what it depends on and what depends on it); where the "
            "code lives and the key entry points; how to run, deploy or operate it; lessons from "
            "past incidents; and a suggested reading order of the sources."
        )
        text, warnings = engine.synthesise(task, citations)
    if text is not None:
        return Brief("onboard", subject, text, sections, "llm", engine.llm.model, warnings)

    if not citations:
        text = f"Nothing in the index matches '{subject}'. Check `devrag stats` to see what is indexed."
        return Brief("onboard", subject, text, sections, "none", None, warnings)
    lines = [f"Onboarding brief: {subject}", ""]
    headings = (
        ("docs", "Start here (documentation):"),
        ("diagrams", "How it fits together (architecture):"),
        ("code", "Key code:"),
        ("incidents", "Past incidents worth knowing:"),
    )
    for name, heading in headings:
        if not sections[name]:
            continue
        lines.append(heading)
        for citation in sections[name]:
            hit = citation.hit
            if name == "incidents":
                lines.append(f"  [{citation.n}] {hit.citation} - {hit.title}")
                if detail := hit.doc_metadata.get("root_cause") or _lead(citation, query):
                    lines.append(f"      Root cause: {detail}")
                continue
            lines.append(f"  [{citation.n}] {hit.citation} - {hit.section or hit.title}")
            if name == "diagrams":
                lines.extend(f"      {line.strip()}" for line in citation.snippet.splitlines()[1:6])
            elif name == "code":
                if summary := hit.metadata.get("summary"):
                    lines.append(f"      {truncate(str(summary), 160)}")
            elif detail := _lead(citation, query):
                lines.append(f"      {detail}")
        lines.append("")
    return Brief(
        "onboard", subject, "\n".join(lines).rstrip(), sections, "extractive", None, warnings
    )
