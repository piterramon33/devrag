"""Source code: symbol- and line-aware chunks.

Python is parsed with ``ast`` so every function, method and class becomes its
own chunk with exact line ranges. Other languages use declaration patterns
to find symbol boundaries, falling back to overlapping line windows. Every
chunk records the lines it came from so an answer can cite ``file#L10-L42``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..models import Chunk, ParsedDocument, SourceType
from .discovery import language_for

MAX_LINES = 80
OVERLAP = 8
MERGE_TARGET = 40
MAX_DECLARATION_CHARS = 400
MAX_LINE_CHARS = 500

_JAVA_LIKE = [
    (r"^\s*(?:(?:public|private|protected|internal|abstract|final|static|sealed|open|data|partial)\s+)*"
     r"(?:class|interface|enum|record|object|struct|trait)\s+(?P<name>\w+)", "class"),
    (r"^\s{1,8}(?:(?:public|private|protected|internal|static|final|abstract|override|async|virtual|"
     r"synchronized)\s+)+[\w<>\[\],.? ]*?\b(?P<name>\w+)\s*\(", "method"),
    (r"^\s*(?:(?:public|private|protected|internal|override|suspend|open|static|mutating)\s+)*"
     r"(?:fun|func|def)\s+(?:<[^>]*>\s*)?(?:[\w.]+\.)?(?P<name>\w+)\s*[(\[]", "function"),
]  # fmt: skip
_JS = [
    (r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(?P<name>[\w$]+)", "function"),
    (r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(?P<name>[\w$]+)", "class"),
    (r"^(?:export\s+)?(?:const|let|var)\s+(?P<name>[\w$]+)\s*(?::[^=]+)?=\s*(?:async\s*)?"
     r"(?:\([^)]*\)|[\w$]+)\s*(?::[^=]+)?=>", "function"),
    (r"^(?:export\s+)?(?:declare\s+)?(?:interface|type|enum)\s+(?P<name>[\w$]+)", "type"),
]  # fmt: skip
_DECLARATIONS: dict[str, list[tuple[str, str]]] = {
    "javascript": _JS,
    "typescript": _JS,
    "go": [
        (r"^func\s+(?:\([^)]*\)\s*)?(?P<name>\w+)", "function"),
        (r"^type\s+(?P<name>\w+)", "type"),
        (r"^(?:const|var)\s+(?P<name>\w+)", "constant"),
    ],
    "rust": [
        (r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(?P<name>\w+)", "function"),
        (r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|mod)\s+(?P<name>\w+)", "type"),
        (r"^impl(?:<[^>]*>)?\s+(?P<name>[\w:<>, ]+?)\s*(?:\{|where|$)", "impl"),
    ],
    "ruby": [
        (r"^\s*def\s+(?P<name>[\w.?!=]+)", "method"),
        (r"^\s*(?:class|module)\s+(?P<name>[\w:]+)", "class"),
    ],
    "php": [
        (r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*function\s+(?P<name>\w+)", "function"),
        (r"^\s*(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+(?P<name>\w+)", "class"),
    ],
    "shell": [(r"^(?:function\s+)?(?P<name>[\w-]+)\s*\(\)", "function")],
    "sql": [
        (r"(?i)^create\s+(?:or\s+replace\s+)?(?:temp(?:orary)?\s+)?(?:unique\s+)?(?:materialized\s+)?"
         r"(?:table|view|function|procedure|index|trigger|type)\s+(?:if\s+not\s+exists\s+)?"
         r"(?P<name>[\w.\"`]+)", "statement"),
    ],
    "terraform": [
        (r'^(?:resource|data|module|variable|output|provider)\s+(?P<name>"[^"]+"(?:\s+"[^"]+")?)', "block"),
    ],
    "protobuf": [(r"^(?:message|service|enum)\s+(?P<name>\w+)", "type")],
    "c": [(r"^(?!(?:if|for|while|switch|return|else|typedef)\b)[A-Za-z_][\w\s*&:<>,]*?\b(?P<name>[A-Za-z_]\w*)\s*\([^;]*$", "function")],
    "java": _JAVA_LIKE,
    "kotlin": _JAVA_LIKE,
    "csharp": _JAVA_LIKE,
    "scala": _JAVA_LIKE,
    "swift": _JAVA_LIKE,
}  # fmt: skip
_DECLARATIONS["cpp"] = _DECLARATIONS["c"]
_COMPILED = {
    lang: [(re.compile(pattern), kind) for pattern, kind in patterns]
    for lang, patterns in _DECLARATIONS.items()
}
_LEADING = ("//", "#", "*", "/*", "@", "--", '"""', "'''")
_COMMENT_MARKERS = re.compile(r"^\s*(?:///?|/\*+|\*+/?|#+!?|--)\s?|\s*\*+/\s*$")


@dataclass
class Unit:
    start: int  # 1-based, inclusive
    end: int
    symbol: str
    kind: str
    summary: str = ""


def _windows(start: int, end: int) -> list[tuple[int, int]]:
    """Split an inclusive line range into overlapping windows of at most MAX_LINES."""
    if end - start + 1 <= MAX_LINES:
        return [(start, end)]
    spans: list[tuple[int, int]] = []
    cursor = start
    while cursor <= end:
        stop = min(cursor + MAX_LINES - 1, end)
        spans.append((cursor, stop))
        if stop == end:
            break
        cursor = stop - OVERLAP + 1
    return spans


def _emit(path: str, language: str, lines: list[str], units: list[Unit]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for unit in units:
        spans = _windows(unit.start, unit.end)
        for part, (start, end) in enumerate(spans, 1):
            # Minified or generated lines are cut short so one chunk cannot hold a whole bundle.
            body = "\n".join(line[:MAX_LINE_CHARS] for line in lines[start - 1 : end]).rstrip()
            if not body.strip():
                continue
            label = f"{unit.symbol} ({unit.kind})" if unit.symbol else unit.kind
            if len(spans) > 1:
                label += f" part {part}/{len(spans)}"
            header = f"{path} :: {label} [{language}]"
            if unit.summary:
                header += f"\n{unit.summary}"
            chunks.append(
                Chunk(
                    text=f"{header}\n{body}",
                    section=unit.symbol or f"lines {start}-{end}",
                    start_line=start,
                    end_line=end,
                    metadata={
                        "language": language,
                        "symbol": unit.symbol,
                        "kind": unit.kind,
                        "summary": unit.summary,
                    },
                )
            )
    return chunks


def _fill_gaps(units: list[Unit], lines: list[str]) -> list[Unit]:
    """Cover the lines between symbols (imports, constants, main guards) with module chunks."""
    units = sorted(units, key=lambda u: u.start)
    filled: list[Unit] = []
    cursor = 1
    for unit in [*units, Unit(len(lines) + 1, len(lines) + 1, "", "")]:
        if unit.start > cursor:
            gap = lines[cursor - 1 : unit.start - 1]
            filled_lines = [i for i, line in enumerate(gap) if line.strip()]
            if filled_lines:
                filled.append(
                    Unit(
                        cursor + filled_lines[0], cursor + filled_lines[-1], "", "module-level code"
                    )
                )
        if unit.kind:
            filled.append(unit)
        cursor = max(cursor, unit.end + 1)
    return filled


def _python_units(text: str) -> list[Unit] | None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    function_types = (ast.FunctionDef, ast.AsyncFunctionDef)

    def unit(node: ast.AST, name: str, kind: str, end: int | None = None) -> Unit:
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        doc = ast.get_docstring(node) or ""
        return Unit(
            start, end or node.end_lineno or node.lineno, name, kind, doc.strip().split("\n")[0]
        )

    units: list[Unit] = []
    for node in tree.body:
        if isinstance(node, function_types):
            units.append(unit(node, node.name, "function"))
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, function_types)]
            whole = unit(node, node.name, "class")
            if whole.end - whole.start + 1 <= MAX_LINES or not methods:
                units.append(whole)
                continue
            # Large class: one chunk for the header, then one per method.
            first_method = min(unit(m, m.name, "method").start for m in methods)
            if first_method > whole.start:
                units.append(unit(node, node.name, "class", end=first_method - 1))
            units.extend(unit(m, f"{node.name}.{m.name}", "method") for m in methods)
    return units


def _generic_units(lines: list[str], language: str) -> list[Unit]:
    patterns = _COMPILED.get(language, [])
    boundaries: list[tuple[int, str, str]] = []
    for index, line in enumerate(lines):
        if len(line) > MAX_DECLARATION_CHARS:
            continue  # minified or generated: not a declaration worth a regex scan
        for regex, kind in patterns:
            match = regex.match(line)
            if match:
                boundaries.append((index, match.group("name").strip(), kind))
                break
    if not boundaries:
        return [Unit(1, len(lines), "", "code")] if lines else []
    # Pull doc comments, decorators and annotations up into the symbol they describe.
    starts: list[int] = []
    floor = 0
    for index, _, _ in boundaries:
        start = index
        while start > floor and lines[start - 1].strip().startswith(_LEADING):
            start -= 1
        starts.append(start)
        floor = index + 1
    units: list[Unit] = []
    for position, (_, name, kind) in enumerate(boundaries):
        start = starts[position]
        end = starts[position + 1] if position + 1 < len(boundaries) else len(lines)
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        # The first line of the doc comment above the declaration, if there is one.
        comment = (
            _COMMENT_MARKERS.sub("", line).strip()
            for line in lines[start : boundaries[position][0]]
        )
        summary = next((text for text in comment if text and not text.startswith("@")), "")
        units.append(Unit(start + 1, end, name, kind, summary))
    # Merge runs of tiny neighbours (one-line types, small helpers) into one chunk.
    merged: list[Unit] = []
    for unit in units:
        previous = merged[-1] if merged else None
        if previous and (unit.end - previous.start + 1) <= MERGE_TARGET:
            symbols = [s for s in (previous.symbol, unit.symbol) if s]
            merged[-1] = Unit(
                previous.start,
                unit.end,
                ", ".join(symbols),
                previous.kind,
                previous.summary or unit.summary,
            )
        else:
            merged.append(unit)
    return merged


def parse_code(path: str, text: str) -> ParsedDocument:
    language = language_for(path) or "text"
    lines = text.splitlines()
    units = _python_units(text) if language == "python" else None
    if units is None:
        units = _generic_units(lines, language)
    chunks = _emit(path, language, lines, _fill_gaps(units, lines))
    symbols = [c.metadata["symbol"] for c in chunks if c.metadata.get("symbol")]
    return ParsedDocument(
        path=path,
        source_type=SourceType.CODE,
        title=PurePosixPath(path).name,
        chunks=chunks,
        metadata={"language": language, "symbols": symbols[:200]},
    )
