"""Technical documentation: heading-aware chunks with a breadcrumb on every chunk.

A chunk that says only "Restart the worker and re-run the migration" is
useless out of context. Prefixing each chunk with its heading path
("Payments runbook > Rollback > Database") makes it retrievable and readable
on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import yaml

from ..models import Chunk, ParsedDocument, SourceType

MAX_CHARS = 1400
_ATX = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ADOC = re.compile(r"^(={1,6})\s+(\S.*?)\s*$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([\w+-]*)")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_EMBEDDED_DIAGRAMS = {"mermaid": "mermaid", "plantuml": "plantuml", "puml": "plantuml"}


@dataclass
class Section:
    level: int
    title: str
    heading_path: list[str]
    start_line: int  # 1-based line of the heading (or of the first body line)
    lines: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class Block:
    start_line: int
    end_line: int
    text: str


def split_frontmatter(text: str) -> tuple[dict, list[str], int]:
    """Return ``(frontmatter, body_lines, line_offset)`` for a ``---`` delimited header."""
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() in {"---", "..."}:
                try:
                    data = yaml.safe_load("\n".join(lines[1:index])) or {}
                except yaml.YAMLError:
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                return data, lines[index + 1 :], index + 1
    return {}, lines, 0


def split_sections(lines: list[str], flavor: str = "markdown", offset: int = 0) -> list[Section]:
    """Cut a document into sections at headings, ignoring ``#`` inside code fences."""
    sections: list[Section] = [Section(0, "", [], offset + 1)]
    stack: list[tuple[int, str]] = []
    rst_levels: list[str] = []
    fence: str | None = None

    def open_section(level: int, title: str, line_no: int) -> None:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sections.append(Section(level, title, [t for _, t in stack], line_no))

    index = 0
    while index < len(lines):
        line = lines[index]
        line_no = offset + index + 1
        fence_match = _FENCE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker[0] * 3
            elif marker.startswith(fence):
                fence = None
            sections[-1].lines.append((line_no, line))
            index += 1
            continue
        if fence is None:
            if flavor == "markdown":
                atx = _ATX.match(line)
                if atx:
                    open_section(len(atx.group(1)), atx.group(2).strip(), line_no)
                    index += 1
                    continue
                nxt = lines[index + 1] if index + 1 < len(lines) else ""
                previous_blank = index == 0 or not lines[index - 1].strip()
                if (
                    line.strip()
                    and previous_blank
                    and re.fullmatch(r"=+\s*|-+\s*", nxt)
                    and len(nxt.strip()) >= 3
                ):
                    open_section(1 if nxt.startswith("=") else 2, line.strip(), line_no)
                    index += 2
                    continue
            elif flavor == "asciidoc":
                adoc = _ADOC.match(line)
                if adoc:
                    open_section(len(adoc.group(1)), adoc.group(2), line_no)
                    index += 1
                    continue
            elif flavor == "rst":
                nxt = lines[index + 1] if index + 1 < len(lines) else ""
                underline = _RST_UNDERLINE.match(nxt)
                if line.strip() and underline and len(nxt.rstrip()) >= len(line.rstrip()):
                    char = underline.group(1)
                    if char not in rst_levels:
                        rst_levels.append(char)
                    open_section(rst_levels.index(char) + 1, line.strip(), line_no)
                    index += 2
                    continue
        sections[-1].lines.append((line_no, line))
        index += 1
    return sections


def split_blocks(lines: list[tuple[int, str]]) -> list[Block]:
    """Group lines into paragraphs, keeping fenced code blocks in one piece."""
    blocks: list[Block] = []
    current: list[tuple[int, str]] = []
    fence: str | None = None

    def flush() -> None:
        if current:
            text = "\n".join(text for _, text in current).rstrip()
            if text.strip():
                blocks.append(Block(current[0][0], current[-1][0], text))
            current.clear()

    for line_no, line in lines:
        fence_match = _FENCE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                flush()
                fence = marker[0] * 3
                current.append((line_no, line))
            elif marker.startswith(fence):
                current.append((line_no, line))
                fence = None
                flush()
            else:
                current.append((line_no, line))
            continue
        if fence is None and not line.strip():
            flush()
            continue
        current.append((line_no, line))
    flush()
    return blocks


def pack_blocks(blocks: list[Block], max_chars: int = MAX_CHARS) -> list[Block]:
    """Greedily merge paragraphs up to ``max_chars``; split any single oversized block by lines."""
    pieces: list[Block] = []
    for block in blocks:
        if len(block.text) <= max_chars * 2:
            pieces.append(block)
            continue
        lines = block.text.split("\n")
        start = 0
        while start < len(lines):
            end, size = start, 0
            while end < len(lines) and (size + len(lines[end]) + 1 <= max_chars or end == start):
                size += len(lines[end]) + 1
                end += 1
            first, last = block.start_line + start, block.start_line + end - 1
            text = "\n".join(lines[start:end])
            # A single line longer than a chunk (unwrapped prose, a pasted blob) is cut at
            # word boundaries; every piece cites that same line.
            while len(text) > max_chars * 2:
                cut = text.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                pieces.append(Block(first, last, text[:cut]))
                text = text[cut:].lstrip()
            pieces.append(Block(first, last, text))
            start = end
    packed: list[Block] = []
    for piece in pieces:
        if packed and len(packed[-1].text) + len(piece.text) + 2 <= max_chars:
            last = packed[-1]
            packed[-1] = Block(last.start_line, piece.end_line, f"{last.text}\n\n{piece.text}")
        else:
            packed.append(piece)
    return packed


def _embedded_diagrams(section: Section, name: str) -> list[Chunk]:
    """Turn ```mermaid / ```plantuml fences inside a doc into diagram chunks."""
    from .diagrams import chunks_from_source  # local import: diagrams imports nothing from docs

    chunks: list[Chunk] = []
    fence: str | None = None
    language = ""
    body: list[str] = []
    start = 0
    for line_no, line in section.lines:
        match = _FENCE.match(line)
        if match and fence is None:
            fence, language, body, start = (
                match.group(1)[0] * 3,
                match.group(2).lower(),
                [],
                line_no,
            )
        elif match and fence is not None and match.group(1).startswith(fence):
            if language in _EMBEDDED_DIAGRAMS and body:
                chunks.extend(
                    chunks_from_source(
                        "\n".join(body), _EMBEDDED_DIAGRAMS[language], name, start + 1, line_no - 1
                    )
                )
            fence = None
        elif fence is not None:
            body.append(line)
    return chunks


def parse_docs(path: str, text: str) -> ParsedDocument:
    suffix = PurePosixPath(path).suffix.lower()
    flavor = {".rst": "rst", ".adoc": "asciidoc", ".txt": "plain"}.get(suffix, "markdown")
    frontmatter, lines, offset = (
        split_frontmatter(text) if flavor == "markdown" else ({}, text.splitlines(), 0)
    )
    sections = split_sections(lines, flavor, offset)
    first_heading = next((s.title for s in sections if s.level == 1), "")
    title = str(frontmatter.get("title") or first_heading or PurePosixPath(path).stem)

    chunks: list[Chunk] = []
    for section in sections:
        trail = [t for t in section.heading_path if t != title] if section.heading_path else []
        breadcrumb = " > ".join([title, *trail])
        section_name = " > ".join(trail) or title
        for block in pack_blocks(split_blocks(section.lines)):
            chunks.append(
                Chunk(
                    text=f"{breadcrumb}\n\n{block.text}",
                    section=section_name,
                    start_line=block.start_line,
                    end_line=block.end_line,
                    metadata={"heading_path": section.heading_path},
                )
            )
        chunks.extend(_embedded_diagrams(section, f"{section_name} ({path})"))
    metadata = {
        k: v for k, v in frontmatter.items() if k in {"tags", "owner", "service", "services"}
    }
    if "service" in metadata and "services" not in metadata:
        metadata["services"] = [str(metadata["service"])]
    return ParsedDocument(path, SourceType.DOCS, title, chunks, metadata)
