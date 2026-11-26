"""Docs, code and incident parsers: structure, line numbers and extracted metadata."""

from __future__ import annotations

import json

from devrag.ingest.code import MAX_LINES, parse_code
from devrag.ingest.discovery import classify, infer_services
from devrag.ingest.docs import parse_docs
from devrag.ingest.incidents import canonical_section, normalise_severity, parse_incident
from devrag.models import SourceType

DOC = """---
title: Payments runbook
service: checkout-api
---
# Payments runbook

Intro paragraph.

## Rollback

Run the rollback command.

```bash
# this is a comment, not a heading
acmectl rollback checkout-api
```

### Database

Restore from the latest snapshot.
"""


def test_docs_chunks_carry_heading_breadcrumbs_and_line_numbers():
    doc = parse_docs("docs/payments.md", DOC)
    assert doc.title == "Payments runbook"
    assert doc.metadata["services"] == ["checkout-api"]
    sections = [c.section for c in doc.chunks]
    assert sections == ["Payments runbook", "Rollback", "Rollback > Database"]
    rollback = doc.chunks[1]
    assert rollback.text.startswith("Payments runbook > Rollback\n\n")
    assert "acmectl rollback checkout-api" in rollback.text
    lines = DOC.splitlines()
    assert lines[rollback.start_line - 1] == "Run the rollback command."
    assert lines[rollback.end_line - 1] == "```"


def test_docs_hash_inside_code_fence_is_not_a_heading():
    doc = parse_docs("x.md", DOC)
    assert not any("this is a comment" in c.section for c in doc.chunks)


def test_docs_long_section_is_split_and_empty_file_gives_no_chunks():
    body = "# Big\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(12))
    doc = parse_docs("big.md", body)
    assert len(doc.chunks) > 2
    assert all(len(c.text) < 3200 for c in doc.chunks)
    assert parse_docs("empty.md", "\n\n").chunks == []
    # One enormous unwrapped line is still cut into chunk-sized pieces.
    blob = parse_docs("blob.md", "# Blob\n\n" + "word " * 50_000)
    assert len(blob.chunks) > 50 and max(len(c.text) for c in blob.chunks) < 3200
    assert {c.start_line for c in blob.chunks} == {3}
    minified = parse_code("bundle.js", "var a=" + "x" * 100_000 + ";\n")
    assert max(len(c.text) for c in minified.chunks) < 1000


def test_docs_rst_headings_and_embedded_mermaid():
    rst = "Guide\n=====\n\nIntro.\n\nSetup\n-----\n\nInstall it.\n"
    assert [c.section for c in parse_docs("guide.rst", rst).chunks] == ["Guide", "Setup"]
    md = "# Arch\n\n```mermaid\nflowchart LR\n  A[Web] --> B[API]\n```\n"
    chunks = parse_docs("arch.md", md).chunks
    diagram = [c for c in chunks if c.source_type is SourceType.DIAGRAM]
    assert diagram and "- Web -> API" in diagram[0].text


PYTHON = '''"""Module docstring."""
import os

LIMIT = 3


@decorator
def top_level(a, b):
    """Add two numbers."""
    return a + b


class Small:
    def method(self):
        return 1
'''


def test_python_symbols_have_exact_line_ranges():
    doc = parse_code("pkg/mod.py", PYTHON)
    by_symbol = {c.metadata["symbol"]: c for c in doc.chunks}
    function = by_symbol["top_level"]
    lines = PYTHON.splitlines()
    assert lines[function.start_line - 1] == "@decorator"
    assert lines[function.end_line - 1] == "    return a + b"
    assert function.metadata["summary"] == "Add two numbers."
    assert "pkg/mod.py :: top_level (function) [python]" in function.text
    assert "Small" in by_symbol
    assert any("LIMIT = 3" in c.text for c in doc.chunks), "module-level code must not be dropped"


def test_python_large_class_splits_into_methods_and_long_function_into_windows():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 12 for i in range(10))
    doc = parse_code("big.py", f"class Big:\n    '''Doc.'''\n{methods}")
    symbols = [c.metadata["symbol"] for c in doc.chunks]
    assert "Big.m0" in symbols and "Big.m9" in symbols

    long_function = "def huge():\n" + "    x = 1\n" * 200
    parts = parse_code("huge.py", long_function).chunks
    assert len(parts) > 2
    assert all(c.end_line - c.start_line + 1 <= MAX_LINES for c in parts)
    assert parts[0].end_line > parts[1].start_line, "windows overlap"


def test_python_syntax_error_falls_back_to_line_windows():
    doc = parse_code("broken.py", "def broken(:\n    pass\n")
    assert doc.chunks and "def broken(:" in doc.chunks[0].text


def test_generic_languages_find_symbols():
    go = (
        "package x\n\n// Reserve holds stock.\nfunc Reserve(a int) error {\n\treturn nil\n}\n"
        + "\n" * 40
        + "func Release() {}\n"
    )
    symbols = [c.metadata["symbol"] for c in parse_code("svc/r.go", go).chunks]
    assert "Reserve" in symbols and "Release" in symbols
    reserve = next(
        c for c in parse_code("svc/r.go", go).chunks if c.metadata["symbol"] == "Reserve"
    )
    assert reserve.metadata["summary"] == "Reserve holds stock."

    ts = "export async function loadUser(id: string) {\n  return id;\n}\n\nexport const save = async (u: User) => {\n  return u;\n};\n"
    assert "loadUser, save" in [c.metadata["symbol"] for c in parse_code("a.ts", ts).chunks]


def test_classify_and_service_inference():
    assert classify("docs/guide.md") is SourceType.DOCS
    assert classify("incidents/2026-01-01-outage.md") is SourceType.INCIDENT
    assert classify("incidents/README.md") is SourceType.DOCS
    assert classify("notes/INC-204-db.md") is SourceType.INCIDENT
    assert classify("notes/x.md", "---\ntype: postmortem\n---\n") is SourceType.INCIDENT
    assert classify("arch/flow.mmd") is SourceType.DIAGRAM
    assert classify("arch/flow.drawio.xml") is SourceType.DIAGRAM
    assert classify("src/app.py") is SourceType.CODE
    assert classify("Dockerfile") is SourceType.CODE
    assert classify("photo.bin") is None
    assert infer_services("services/checkout-api/app.py") == ["checkout-api"]
    assert infer_services("docs/readme.md") == []


INCIDENT = """---
id: INC-7
title: Cache stampede
severity: SEV-2
services: [catalog, search]
date: 2026-02-03
---
# INC-7: Cache stampede

## Summary

The cache expired for every key at once.

## Root Cause Analysis

All keys shared one TTL.

## Mitigation

Added jitter to the TTL.
"""


def test_incident_frontmatter_fields_and_sections():
    doc = parse_incident("incidents/2026-02-03-cache.md", INCIDENT)
    meta = doc.metadata
    assert doc.title == "INC-7: Cache stampede"
    assert (meta["incident_id"], meta["severity"], meta["date"]) == ("INC-7", "sev2", "2026-02-03")
    assert meta["services"] == ["catalog", "search"]
    assert meta["root_cause"] == "All keys shared one TTL."
    assert meta["resolution"] == "Added jitter to the TTL."
    overview = doc.chunks[0]
    assert overview.metadata["incident_section"] == "overview"
    assert "Root cause: All keys shared one TTL." in overview.text
    root = next(c for c in doc.chunks if c.metadata["incident_section"] == "root_cause")
    assert root.text.startswith(
        "Incident INC-7: Cache stampede | service: catalog, search | severity: sev2"
    )
    assert INCIDENT.splitlines()[root.start_line - 1] == "All keys shared one TTL."


def test_incident_inline_fields_without_frontmatter():
    text = "# Outage in billing\n\n**Severity:** P1\n**Service:** billing\n\n## What happened\n\nIt broke.\n\n## Fix\n\nRestarted.\n"
    doc = parse_incident("incidents/2026-04-05-INC-88.md", text)
    assert doc.metadata["incident_id"] == "INC-88"
    assert doc.metadata["severity"] == "sev1"
    assert doc.metadata["services"] == ["billing"]
    assert doc.metadata["date"] == "2026-04-05"
    assert doc.metadata["resolution"] == "Restarted."


def test_incident_json_export_and_helpers():
    record = {"id": "INC-9", "title": "Queue backlog", "severity": "high", "service": "worker",
              "root_cause": "A poison message.", "resolution": "Moved it to the DLQ.",
              "timeline": [{"at": "10:00", "event": "alert fired"}]}  # fmt: skip
    doc = parse_incident("incidents/inc-9.json", json.dumps(record))
    assert doc.metadata["severity"] == "sev2"
    assert doc.metadata["root_cause"] == "A poison message."
    assert any("10:00 alert fired" in c.text for c in doc.chunks)
    assert canonical_section("5 Whys / Root Cause") == "root_cause"
    assert canonical_section("Random notes") == "other"
    assert normalise_severity("Sev 3") == "sev3"
