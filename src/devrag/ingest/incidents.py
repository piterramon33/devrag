"""Incident reports and postmortems.

The valuable parts of a postmortem are structured: which service, how bad,
when, what the root cause was and how it was fixed. This parser extracts
those fields (from YAML front matter, from ``**Severity:** SEV1`` style
lines, or from JSON/YAML exports) and stores them as metadata, so a
troubleshooting query can answer "has this happened before, and what fixed
it?" rather than only returning similar-looking text.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Any

import yaml

from ..models import Chunk, ParsedDocument, SourceType
from ..textutil import truncate
from .docs import pack_blocks, split_blocks, split_frontmatter, split_sections

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "overview", "tl;dr", "tldr", "what happened", "description", "abstract"),
    "impact": ("impact", "customer impact", "user impact", "blast radius"),
    "detection": ("detection", "how we detected", "how was it detected", "alerting"),
    "timeline": ("timeline", "sequence of events", "chronology"),
    "root_cause": (
        "root cause", "root causes", "cause", "causes", "why it happened", "trigger",
        "contributing factors", "root cause analysis", "analysis",
    ),
    "resolution": (
        "resolution", "mitigation", "fix", "remediation", "recovery", "how we fixed it",
        "resolution and recovery",
    ),
    "action_items": (
        "action items", "follow-ups", "follow ups", "followups", "corrective actions",
        "next steps", "preventive actions", "prevention",
    ),
    "lessons": ("lessons learned", "lessons", "what went well", "what went wrong", "learnings"),
}  # fmt: skip
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "incident", "incident id", "incident_id", "key", "ticket"),
    "title": ("title", "name"),
    "severity": ("severity", "sev", "priority"),
    "services": (
        "service", "services", "component", "components", "system", "systems",
        "affected service", "affected services", "affected_services",
    ),
    "date": ("date", "started", "started at", "started_at", "start", "occurred", "detected at", "detected_at"),
    "resolved": ("resolved", "resolved at", "resolved_at", "end", "ended"),
    "duration": ("duration", "time to resolve", "ttr"),
    "status": ("status", "state"),
    "tags": ("tags", "labels"),
    "authors": ("authors", "author", "owner", "owners", "incident commander"),
}  # fmt: skip
_INLINE_FIELD = re.compile(
    r"^\s*(?:[-*|]\s*)?\**\s*(?P<key>[A-Za-z][A-Za-z _]{1,28}?)\s*\**\s*(?::|\|)\s*\**\s*(?P<value>.+?)\s*\|?\s*$"
)
_ID_IN_NAME = re.compile(r"\b(?:INC|PM|SEV|RCA|IR)[-_ ]?\d+\b", re.I)
_DATE_IN_NAME = re.compile(r"\d{4}-\d{2}-\d{2}")
_SEVERITY_WORDS = {
    "critical": "sev1", "high": "sev2", "major": "sev2", "medium": "sev3",
    "moderate": "sev3", "low": "sev4", "minor": "sev4",
}  # fmt: skip


def canonical_section(heading: str) -> str:
    """Map a heading like "5 Whys / Root Cause" onto one of the known section names."""
    name = re.sub(r"[^a-z;\- ]+", " ", heading.lower()).strip()
    best, best_length = "other", 0
    for canonical, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            if name == alias:
                return canonical
            if re.search(rf"\b{re.escape(alias)}\b", name) and len(alias) > best_length:
                best, best_length = canonical, len(alias)
    return best


def normalise_severity(value: Any) -> str:
    text = str(value).strip().lower()
    match = re.search(r"(?:sev(?:erity)?|p)[\s\-_]*([0-5])\b", text) or re.fullmatch(
        r"([0-5])", text
    )
    if match:
        return f"sev{match.group(1)}"
    return _SEVERITY_WORDS.get(text, text)


def _field_for(key: str) -> str | None:
    key = key.strip().lower().replace("_", " ")
    for field, aliases in FIELD_ALIASES.items():
        if key in {a.replace("_", " ") for a in aliases}:
            return field
    return None


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [part.strip() for part in re.split(r"[,;]", str(value)) if part.strip()]


def _normalise_fields(raw: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in raw.items():
        field = _field_for(str(key))
        if field is None or value in (None, "", []):
            continue
        if field in {"services", "tags", "authors"}:
            fields.setdefault(field, []).extend(_as_list(value))
        elif field == "severity":
            fields[field] = normalise_severity(value)
        else:
            fields.setdefault(field, str(value).strip())
    return fields


def _header(fields: dict[str, Any]) -> str:
    incident_id, title = str(fields["id"]), str(fields["title"])
    # Titles such as "INC-1042: Checkout timeouts" already carry the ID.
    if title.lower().startswith(incident_id.lower()):
        title = title[len(incident_id) :].lstrip(" :-") or title
    parts = [f"Incident {incident_id}: {title}"]
    if fields.get("services"):
        parts.append("service: " + ", ".join(fields["services"]))
    for key in ("severity", "date", "status"):
        if fields.get(key):
            parts.append(f"{key}: {fields[key]}")
    return " | ".join(parts)


Numbered = list[tuple[int, str]]


def _build(
    path: str, fields: dict[str, Any], sections: list[tuple[str, Numbered]]
) -> ParsedDocument:
    """``sections`` is a list of ``(heading, numbered lines)`` in document order."""
    stem = PurePosixPath(path).stem
    id_match = _ID_IN_NAME.search(stem) or _ID_IN_NAME.search(str(fields.get("title", "")))
    fields.setdefault(
        "id", id_match.group(0).upper().replace("_", "-").replace(" ", "-") if id_match else stem
    )
    fields.setdefault("title", stem.replace("-", " ").replace("_", " "))
    if "date" not in fields and (date := _DATE_IN_NAME.search(stem)):
        fields["date"] = date.group(0)
    header = _header(fields)

    by_kind: dict[str, str] = {}
    for heading, numbered in sections:
        kind = canonical_section(heading)
        body = "\n".join(line for _, line in numbered).strip()
        if kind != "other" and kind not in by_kind and body:
            by_kind[kind] = body

    overview = [header]
    for kind, label in (
        ("summary", "Summary"),
        ("root_cause", "Root cause"),
        ("resolution", "Resolution"),
    ):
        if kind in by_kind:
            overview.append(f"{label}: {truncate(by_kind[kind], 420)}")
    last_line = max((numbered[-1][0] for _, numbered in sections if numbered), default=1)
    chunks = [
        Chunk("\n".join(overview), "Overview", 1, last_line, {"incident_section": "overview"})
    ]
    for heading, numbered in sections:
        for block in pack_blocks(split_blocks(numbered), max_chars=1600):
            chunks.append(
                Chunk(
                    text=f"{header}\n\n## {heading}\n{block.text}",
                    section=heading,
                    start_line=block.start_line,
                    end_line=block.end_line,
                    metadata={"incident_section": canonical_section(heading)},
                )
            )
    metadata = {
        "incident_id": fields["id"],
        "severity": fields.get("severity", ""),
        "services": fields.get("services", []),
        "date": fields.get("date", ""),
        "status": fields.get("status", ""),
        "tags": fields.get("tags", []),
        "summary": truncate(by_kind.get("summary", ""), 400),
        "root_cause": truncate(by_kind.get("root_cause", ""), 500),
        "resolution": truncate(by_kind.get("resolution", ""), 500),
    }
    return ParsedDocument(
        path, SourceType.INCIDENT, header.split(" | ")[0][len("Incident ") :], chunks, metadata
    )


def _parse_markdown(path: str, text: str) -> ParsedDocument:
    frontmatter, lines, offset = split_frontmatter(text)
    fields = _normalise_fields(frontmatter)
    sections = split_sections(lines, "markdown", offset)
    title = next((s.title for s in sections if s.level == 1), "")
    if title:
        fields.setdefault("title", title)
    # Fields written as "**Severity:** SEV1" or "| Service | checkout |" near the top.
    inline: dict[str, Any] = {}
    for line in lines[:40]:
        match = _INLINE_FIELD.match(line)
        if match and _field_for(match.group("key")):
            inline.setdefault(match.group("key"), match.group("value").strip("*` "))
    for key, value in _normalise_fields(inline).items():
        fields.setdefault(key, value)

    def is_field_line(line: str) -> bool:
        match = _INLINE_FIELD.match(line)
        return bool(match and _field_for(match.group("key")))

    parsed: list[tuple[str, Numbered]] = []
    for section in sections:
        numbered = section.lines
        heading = section.title
        if section.level <= 1:
            # Text directly under the title, minus the "Severity: ..." field lines, is the summary.
            heading = "Summary"
            numbered = [(n, line) for n, line in numbered if not is_field_line(line)]
        if any(line.strip() for _, line in numbered):
            parsed.append((heading, numbered))
    return _build(path, fields, parsed)


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        rendered = []
        for item in value:
            if isinstance(item, dict):
                rendered.append(
                    "- " + " ".join(str(v) for v in item.values() if v not in (None, ""))
                )
            else:
                rendered.append(f"- {item}")
        return "\n".join(rendered)
    if isinstance(value, dict):
        return "\n".join(f"- {k}: {v}" for k, v in value.items())
    return str(value)


def _parse_structured(path: str, data: Any) -> ParsedDocument:
    records = data if isinstance(data, list) else [data]
    records = [r for r in records if isinstance(r, dict)]
    if not records:
        raise ValueError("Structured incident file must contain an object or a list of objects.")
    documents = []
    for record in records:
        fields = _normalise_fields(record)
        # Structured exports have no meaningful line numbers, so every section cites line 1.
        sections = [
            (
                str(key).replace("_", " ").strip().capitalize(),
                [(1, line) for line in _render(value).split("\n")],
            )
            for key, value in record.items()
            if _field_for(str(key)) is None and value not in (None, "", [], {})
        ]
        documents.append(_build(path, fields, sections))
    first = documents[0]
    for extra in documents[1:]:
        first.chunks.extend(extra.chunks)
        first.metadata["services"] = sorted(
            {*first.metadata["services"], *extra.metadata["services"]}
        )
    if len(documents) > 1:
        first.title = f"{PurePosixPath(path).name} ({len(documents)} incidents)"
    return first


def parse_incident(path: str, text: str) -> ParsedDocument:
    suffix = PurePosixPath(path).suffix.lower()
    if suffix == ".json":
        return _parse_structured(path, json.loads(text))
    if suffix in {".yaml", ".yml"}:
        return _parse_structured(path, yaml.safe_load(text))
    return _parse_markdown(path, text)
