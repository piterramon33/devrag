"""Architecture diagrams: parse diagram source into components and relations.

A diagram is a graph, and the questions people ask about it are graph
questions: "what calls the payments service?", "what happens after the order
is placed?". Embedding the raw Mermaid or XML answers none of them, so this
module parses the source into nodes and edges and renders sentences such as
``Checkout API -> Payments Service: charge card`` plus a per-component
dependency summary.

Supported: Mermaid (flowchart/graph, sequenceDiagram, stateDiagram, erDiagram),
PlantUML (component, deployment and sequence diagrams) and draw.io files
(plain or compressed). Anything else is indexed as raw text.
"""

from __future__ import annotations

import base64
import html
import re
import zlib
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import unquote

from defusedxml import ElementTree

from ..models import Chunk, ParsedDocument, SourceType

SINGLE_CHUNK_CHARS = 2400
BATCH = 30
MAX_COMPONENT_CHUNKS = 80
# Guards against hostile input: diagram statements are short, so a very long line is
# skipped rather than fed to the parser's regular expressions.
MAX_LINE_CHARS = 2000
MAX_INFLATED_BYTES = 20_000_000


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    directed: bool = True
    both: bool = False
    reply: bool = False  # dashed response arrow in a sequence diagram


@dataclass
class Graph:
    kind: str
    title: str = ""
    nodes: dict[str, str] = field(default_factory=dict)  # id -> label, in first-seen order
    edges: list[Edge] = field(default_factory=list)
    groups: dict[str, list[str]] = field(default_factory=dict)  # group label -> node ids
    notes: list[str] = field(default_factory=list)
    ordered: bool = False  # True when edge order is meaningful (sequence diagrams)
    timeline: list[Edge | str] = field(default_factory=list)

    def add_node(self, node_id: str, label: str | None = None, group: str | None = None) -> None:
        if node_id not in self.nodes:
            self.nodes[node_id] = label or node_id
            if group:
                self.groups.setdefault(group, []).append(node_id)
        elif label:
            self.nodes[node_id] = label

    def add_edge(self, edge: Edge) -> None:
        self.add_node(edge.src)
        self.add_node(edge.dst)
        edge.label = clean_label(edge.label)
        self.edges.append(edge)
        self.timeline.append(edge)

    def is_empty(self) -> bool:
        return not self.nodes and not self.edges


def clean_label(text: str | None) -> str:
    """Strip quotes, HTML and icon markup from a diagram label."""
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>|\\n", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\bfa[bsrl]?:fa-[\w-]+", "", text)
    text = text.strip().strip("\"'`").strip()
    return re.sub(r"\s+", " ", text)


# --------------------------------------------------------------------- rendering


def render_graph(graph: Graph, name: str, start_line: int = 1, end_line: int = 1) -> list[Chunk]:
    """Turn a parsed graph into one or more text chunks."""

    def label(node_id: str) -> str:
        return graph.nodes.get(node_id, node_id)

    def arrow(edge: Edge) -> str:
        if graph.ordered and edge.reply:
            return "-->"
        return "<->" if edge.both else ("->" if edge.directed else "--")

    title = graph.title or name
    head = f"Architecture diagram: {title} ({graph.kind})"
    intro = [head]
    labels = list(dict.fromkeys(label(n) for n in graph.nodes))
    if labels:
        intro.append("Components: " + ", ".join(labels))
    for group, members in graph.groups.items():
        intro.append(f"{group} contains: " + ", ".join(label(m) for m in members))
    intro.extend(f"Note: {note}" for note in graph.notes)

    relations: list[str] = []
    if graph.ordered:
        step = 0
        for item in graph.timeline:
            if isinstance(item, Edge):
                step += 1
                suffix = f": {item.label}" if item.label else ""
                relations.append(
                    f"{step}. {label(item.src)} {arrow(item)} {label(item.dst)}{suffix}"
                )
            else:
                relations.append(f"   [{item}]")
    else:
        for edge in graph.edges:
            suffix = f": {edge.label}" if edge.label else ""
            relations.append(f"- {label(edge.src)} {arrow(edge)} {label(edge.dst)}{suffix}")

    outgoing: dict[str, list[str]] = {}
    incoming: dict[str, list[str]] = {}
    for edge in graph.edges:
        if graph.ordered and edge.reply:
            continue  # a response is not a dependency of the responder on the caller
        pairs = [(edge.src, edge.dst)] + (
            [(edge.dst, edge.src)] if edge.both or not edge.directed else []
        )
        for src, dst in pairs:
            if label(dst) not in outgoing.setdefault(src, []):
                outgoing[src].append(label(dst))
            if label(src) not in incoming.setdefault(dst, []):
                incoming[dst].append(label(src))
    summaries: dict[str, list[str]] = {}
    for node_id in graph.nodes:
        parts = []
        if outgoing.get(node_id):
            parts.append("depends on (calls or sends to): " + ", ".join(outgoing[node_id]))
        if incoming.get(node_id):
            parts.append("is used by (called from): " + ", ".join(incoming[node_id]))
        if parts:
            summaries[node_id] = parts

    metadata = {
        "diagram_kind": graph.kind,
        "components": labels[:100],
        "relations": len(graph.edges),
    }
    relation_title = "Sequence of interactions:" if graph.ordered else "Relations:"

    def chunk(lines: list[str], section: str = title, **extra: str) -> Chunk:
        return Chunk(
            "\n".join(lines),
            section,
            start_line,
            end_line,
            {**metadata, **extra},
            SourceType.DIAGRAM,
        )

    # Overview: the whole diagram. Sequence diagrams also carry the dependency summary here,
    # because their value is the ordered flow and they get no per-component chunks.
    sections = [(relation_title, relations)]
    if graph.ordered:
        dependencies = [f"- {label(n)} " + "; ".join(parts) for n, parts in summaries.items()]
        sections.append(("Dependencies by component:", dependencies))
    whole = [*intro]
    for section_title, lines in sections:
        if lines:
            whole += [section_title, *lines]
    if len("\n".join(whole)) <= SINGLE_CHUNK_CHARS:
        chunks = [chunk(whole)]
    else:
        chunks = [chunk(intro)]
        for section_title, lines in sections:
            batches = [lines[i : i + BATCH] for i in range(0, len(lines), BATCH)]
            for index, batch in enumerate(batches, 1):
                part = f" (part {index}/{len(batches)})" if len(batches) > 1 else ""
                chunks.append(chunk([head, section_title.rstrip(":") + part + ":", *batch]))

    # One small chunk per component, so "what depends on X?" retrieves X's neighbourhood
    # instead of competing with every other relation in the diagram.
    if not graph.ordered and len(graph.nodes) <= MAX_COMPONENT_CHUNKS:
        group_of = {member: group for group, members in graph.groups.items() for member in members}
        for node_id, parts in summaries.items():
            name_of = label(node_id)
            lines = [f"{head} - component: {name_of}"]
            if node_id in group_of:
                lines.append(f"{name_of} is part of {group_of[node_id]}")
            lines.extend(f"{name_of} {part}" for part in parts)
            lines.append("Relations:")
            for edge in graph.edges:
                if node_id in (edge.src, edge.dst):
                    suffix = f": {edge.label}" if edge.label else ""
                    lines.append(f"- {label(edge.src)} {arrow(edge)} {label(edge.dst)}{suffix}")
            chunks.append(chunk(lines, f"{title} > {name_of}", component=name_of))
    return chunks


def _raw_chunks(source: str, name: str, kind: str, start_line: int, end_line: int) -> list[Chunk]:
    text = source.strip()
    if not text:
        return []
    metadata = {"diagram_kind": f"{kind} (unparsed)", "components": [], "relations": 0}
    return [
        Chunk(
            f"Diagram source: {name} ({kind})\n{text[:4000]}",
            name,
            start_line,
            end_line,
            metadata,
            SourceType.DIAGRAM,
        )
    ]


# ----------------------------------------------------------------------- mermaid

_QUOTED = re.compile(r'"([^"]*)"')
_PLACEHOLDER = re.compile(r"\x00(\d+)\x00")
_FLOW_ID = re.compile(r"[A-Za-z0-9_]+(?:[.\-][A-Za-z0-9_]+)*")
_FLOW_SHAPES = [
    re.compile(pattern)
    for pattern in (
        r"\(\(\((.*?)\)\)\)", r"\(\[(.*?)\]\)", r"\[\[(.*?)\]\]", r"\[\((.*?)\)\]",
        r"\(\((.*?)\)\)", r"\{\{(.*?)\}\}", r"\[[/\\](.*?)[/\\]\]", r"\[(.*?)\]",
        r"\((.*?)\)", r"\{(.*?)\}", r">(.*?)\]",
    )
]  # fmt: skip
_FLOW_ATTRS = re.compile(r"@\{(.*?)\}")
_ARROW_PLAIN = re.compile(
    r"\s*(?P<back><)?(?P<body>-{2,}>|-{2,}[ox](?=\s|$)|-{3,}|={2,}>|={3,}|-\.+->?|~{3,})"
    r"(?:\s*\|(?P<label>[^|]*)\|)?\s*"
)
_ARROW_TEXT = re.compile(
    r"\s*(?P<back><)?(?:(?:--|==)\s*(?P<label>[^\s\-=|>][^|>]*?)\s*"
    r"(?P<body>-{2,}>|={2,}>|-{2,}[ox](?=\s|$)|-{2,}|={2,})"
    r"|-\.\s*(?P<dlabel>[^\s.|>][^|>]*?)\s*(?P<dbody>\.+->?))\s*"
)
_FLOW_SKIP = frozenset(
    {"classDef", "class", "style", "linkStyle", "click", "direction", "accTitle", "accDescr"}
)
_SEQ_MESSAGE = re.compile(
    r"^(?P<a>.+?)\s*(?P<arrow><<-->>|<<->>|-->>|->>|--\)|-\)|--x|-x|-->|->)\s*[+-]?\s*"
    r"(?P<b>[^:]+?)\s*(?::\s*(?P<msg>.*))?$"
)
_SEQ_BLOCKS = ("loop", "alt", "else", "opt", "par", "and", "critical", "option", "break")
_STATE_EDGE = re.compile(
    r"^(?P<a>\[\*\]|[\w.\-]+)\s*-->\s*(?P<b>\[\*\]|[\w.\-]+)\s*(?::\s*(?P<label>.*))?$"
)
_ER_EDGE = re.compile(
    r"^(?P<a>[\w\-]+)\s+(?P<rel>\S*(?:--|\.\.)\S*)\s+(?P<b>[\w\-]+)\s*(?::\s*(?P<label>.+))?$"
)


def _restore(text: str, store: list[str]) -> str:
    return _PLACEHOLDER.sub(lambda m: store[int(m.group(1))], text)


def _flow_statement(
    statement: str, store: list[str], graph: Graph, group: str | None, subgraphs: dict[str, str]
) -> None:
    """Parse one flowchart statement such as ``A[Web] -->|HTTPS| B & C --> D``."""

    def node_group(position: int) -> tuple[list[str], int]:
        ids: list[str] = []
        while True:
            while position < len(statement) and statement[position].isspace():
                position += 1
            match = _FLOW_ID.match(statement, position)
            if not match:
                return ids, position
            node_id, position = match.group(0), match.end()
            label: str | None = None
            attrs = _FLOW_ATTRS.match(statement, position)
            if attrs:
                position = attrs.end()
                found = re.search(r"label\s*:\s*([^,}]+)", _restore(attrs.group(1), store))
                label = clean_label(found.group(1)) if found else None
            else:
                for shape in _FLOW_SHAPES:
                    shaped = shape.match(statement, position)
                    if shaped:
                        label, position = (
                            clean_label(_restore(shaped.group(1), store)),
                            shaped.end(),
                        )
                        break
            style = re.compile(r":::[\w-]+").match(statement, position)
            if style:
                position = style.end()
            if node_id in subgraphs:
                graph.add_node(node_id, subgraphs[node_id])
            else:
                graph.add_node(node_id, label, group)
            ids.append(node_id)
            ampersand = re.compile(r"\s*&").match(statement, position)
            if not ampersand:
                return ids, position
            position = ampersand.end()

    previous, position = node_group(0)
    while previous:
        match = _ARROW_PLAIN.match(statement, position) or _ARROW_TEXT.match(statement, position)
        if not match:
            return
        current, next_position = node_group(match.end())
        if not current:
            return
        groups = match.groupdict()
        body = groups.get("body") or groups.get("dbody") or ""
        label = _restore(groups.get("label") or groups.get("dlabel") or "", store)
        directed = body.endswith((">", "o", "x"))
        for src in previous:
            for dst in current:
                graph.add_edge(
                    Edge(src, dst, label, directed, bool(groups.get("back")) and directed)
                )
        previous, position = current, next_position


def _mermaid_flow(lines: list[str]) -> Graph:
    graph = Graph("flowchart")
    stack: list[str] = []
    subgraphs: dict[str, str] = {}
    for raw in lines:
        store: list[str] = []

        def protect(match: re.Match[str], _store: list[str] = store) -> str:
            _store.append(match.group(1))
            return f"\x00{len(_store) - 1}\x00"

        for statement in _QUOTED.sub(protect, raw).split(";"):
            statement = statement.strip()
            if not statement:
                continue
            keyword = statement.split()[0]
            if keyword in _FLOW_SKIP:
                continue
            if keyword == "end":
                if stack:
                    stack.pop()
                continue
            if keyword == "subgraph":
                rest = statement[len("subgraph") :].strip()
                titled = re.match(r"^([\w.\-]+)\s*\[(.*)\]$", rest)
                title = clean_label(_restore(titled.group(2) if titled else rest, store))
                subgraphs[titled.group(1) if titled else rest] = title
                stack.append(title)
                continue
            _flow_statement(statement, store, graph, stack[-1] if stack else None, subgraphs)
    return graph


def _mermaid_sequence(lines: list[str]) -> Graph:
    graph = Graph("sequence diagram", ordered=True)
    for line in lines:
        keyword = line.split()[0] if line.split() else ""
        lowered = keyword.lower()
        rest = line[len(keyword) :].strip()
        if lowered in {"participant", "actor"} or (lowered == "create" and rest):
            if lowered == "create":
                rest = re.sub(r"^(?:participant|actor)\s+", "", rest)
            rest = re.sub(r"@\{.*\}", "", rest).strip()
            node_id, _, alias = rest.partition(" as ")
            graph.add_node(node_id.strip(), clean_label(alias) or node_id.strip())
        elif lowered == "note":
            graph.timeline.append("note " + clean_label(rest))
        elif lowered in _SEQ_BLOCKS:
            graph.timeline.append(f"{lowered}: {clean_label(rest)}" if rest else lowered)
        elif lowered == "title":
            graph.title = clean_label(rest.lstrip(":"))
        elif lowered in {
            "end",
            "activate",
            "deactivate",
            "autonumber",
            "box",
            "rect",
            "destroy",
            "link",
            "links",
        }:
            continue
        else:
            message = _SEQ_MESSAGE.match(line)
            if message:
                arrow = message.group("arrow")
                graph.add_edge(
                    Edge(
                        message.group("a").strip(),
                        message.group("b").strip(),
                        message.group("msg") or "",
                        both=arrow.startswith("<<"),
                        reply=arrow.startswith("--"),
                    )
                )
    return graph


def _mermaid_state(lines: list[str]) -> Graph:
    graph = Graph("state diagram")
    for line in lines:
        alias = re.match(r'^state\s+"([^"]+)"\s+as\s+([\w.\-]+)', line)
        if alias:
            graph.add_node(alias.group(2), clean_label(alias.group(1)))
            continue
        edge = _STATE_EDGE.match(line)
        if edge:
            src = "[start]" if edge.group("a") == "[*]" else edge.group("a")
            dst = "[end]" if edge.group("b") == "[*]" else edge.group("b")
            graph.add_edge(Edge(src, dst, edge.group("label") or ""))
    return graph


def _mermaid_er(lines: list[str]) -> Graph:
    graph = Graph("entity-relationship diagram")
    for line in lines:
        edge = _ER_EDGE.match(line)
        if edge:
            graph.add_edge(
                Edge(edge.group("a"), edge.group("b"), edge.group("label") or "", directed=False)
            )
        elif entity := re.match(r"^([\w\-]+)\s*\{", line):
            graph.add_node(entity.group(1))
    return graph


def parse_mermaid(source: str) -> Graph | None:
    """Parse Mermaid source. Returns ``None`` for diagram types that are not supported."""
    lines = source.splitlines()
    title = ""
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                found = re.search(r"^\s*title\s*:\s*(.+)$", "\n".join(lines[1:index]), re.M)
                title = clean_label(found.group(1)) if found else ""
                lines = lines[index + 1 :]
                break
    body = [re.sub(r"%%.*$", "", line).strip() for line in lines if len(line) <= MAX_LINE_CHARS]
    body = [line for line in body if line]
    if not body:
        return None
    kind = body[0].split()[0].rstrip(";")
    parsers = {"graph": _mermaid_flow, "flowchart": _mermaid_flow, "sequenceDiagram": _mermaid_sequence,
               "erDiagram": _mermaid_er}  # fmt: skip
    if kind in parsers:
        graph = parsers[kind](body[1:])
    elif kind.startswith("stateDiagram"):
        graph = _mermaid_state(body[1:])
    else:
        return None
    graph.kind = f"Mermaid {graph.kind}"
    graph.title = graph.title or title
    return graph


# ---------------------------------------------------------------------- plantuml

_PUML_COMPONENT_KINDS = frozenset(
    """component interface node cloud rectangle package frame folder agent artifact storage
    usecase class object state card file stack""".split()
)
_PUML_DECLARATION = re.compile(
    r"^(?P<kind>participant|actor|boundary|control|entity|database|collections|queue|component|"
    r"interface|node|cloud|rectangle|package|frame|folder|agent|artifact|storage|usecase|class|"
    r"object|state|card|file|stack)\s+"
    r'(?:"(?P<quoted>[^"]+)"|\[(?P<bracket>[^\]]+)\]|(?P<bare>[\w.\-]+))'
    r'(?:\s+as\s+(?:"(?P<alias_quoted>[^"]+)"|(?P<alias>[\w.\-]+)))?',
    re.I,
)
_PUML_SHORTHAND = re.compile(r"^\[(?P<label>[^\]]+)\]\s+as\s+(?P<id>[\w.\-]+)")
_PUML_ENDPOINT = r'(?:\[[^\]]+\]|"[^"]+"|\([^)]+\)|[\w.]+)'
_PUML_RELATION = re.compile(
    rf"^(?P<a>{_PUML_ENDPOINT})\s*"
    r"(?P<arrow>[<o*#x]?[\-.=~]+(?:\[[^\]]*\])?(?:up|down|left|right|[udlr])?[\-.=~]*[>ox*#]{0,2})\s*"
    rf"(?P<b>{_PUML_ENDPOINT})\s*(?:\+\+|--|\*\*|!!)?\s*(?::\s*(?P<label>.*))?$"
)


def parse_plantuml(source: str) -> Graph:
    graph = Graph("PlantUML diagram")
    by_label: dict[str, str] = {}
    stack: list[str | None] = []
    component_like = False

    def endpoint(token: str) -> str:
        nonlocal component_like
        if token[0] in '["(':
            component_like = component_like or token[0] != '"'
            label = clean_label(token[1:-1])
            node_id = by_label.get(label, label)
            graph.add_node(node_id, label, current_group())
            return node_id
        graph.add_node(token, None, current_group())
        return token

    def current_group() -> str | None:
        return next((g for g in reversed(stack) if g), None)

    for raw in source.splitlines():
        line = raw.strip()
        lowered = line.lower()
        if (
            len(line) > MAX_LINE_CHARS
            or not line
            or line.startswith(("'", "/'", "!", "skinparam", "hide ", "show ", "@enduml"))
        ):
            continue
        if lowered.startswith("@startuml") or lowered in {
            "left to right direction",
            "top to bottom direction",
        }:
            continue
        if lowered.startswith("title "):
            graph.title = clean_label(line[6:])
            continue
        if lowered.startswith("=="):
            graph.timeline.append(clean_label(line.strip("= ")))
            continue
        if lowered.startswith("note ") and ":" in line:
            graph.notes.append(clean_label(line.split(":", 1)[1]))
            continue
        if line == "}":
            if stack:
                stack.pop()
            continue
        shorthand = _PUML_SHORTHAND.match(line)
        declaration = None if shorthand else _PUML_DECLARATION.match(line)
        if shorthand:
            component_like = True
            label = clean_label(shorthand.group("label"))
            by_label[label] = shorthand.group("id")
            graph.add_node(shorthand.group("id"), label, current_group())
            continue
        if declaration:
            kind = declaration.group("kind").lower()
            component_like = component_like or kind in _PUML_COMPONENT_KINDS
            first_quoted = declaration.group("quoted") or declaration.group("bracket")
            first = first_quoted or declaration.group("bare")
            alias_quoted, alias = declaration.group("alias_quoted"), declaration.group("alias")
            if alias_quoted:  # participant api as "Checkout API"
                node_id, label = first, alias_quoted
            elif alias:  # component "Checkout API" as api
                node_id, label = alias, first
            else:
                node_id, label = first, first
            label = clean_label(label)
            if line.endswith("{"):
                stack.append(label)
            else:
                by_label[label] = node_id
                graph.add_node(node_id, label, current_group())
            continue
        if line.endswith("{"):
            stack.append(None)
            continue
        relation = _PUML_RELATION.match(line)
        if relation:
            arrow = relation.group("arrow")
            src, dst = endpoint(relation.group("a")), endpoint(relation.group("b"))
            points_left = arrow.startswith("<")
            points_right = arrow.rstrip("ox*#").endswith(">")
            if points_left and not points_right:
                src, dst = dst, src
            graph.add_edge(
                Edge(
                    src,
                    dst,
                    relation.group("label") or "",
                    points_left or points_right,
                    points_left and points_right,
                    reply=bool(re.search(r"--|\.\.", arrow)),
                )
            )
    graph.ordered = not component_like and bool(graph.edges)
    if graph.ordered:
        graph.kind = "PlantUML sequence diagram"
    return graph


# ----------------------------------------------------------------------- draw.io


def _drawio_models(root) -> list[tuple[str, object]]:  # noqa: ANN001 - ElementTree element
    """Yield ``(page name, mxGraphModel element)`` for every page, inflating compressed pages."""
    if root.tag == "mxGraphModel":
        return [("", root)]
    models = []
    for index, diagram in enumerate(root.iter("diagram"), 1):
        name = diagram.get("name") or f"Page {index}"
        model = diagram.find("mxGraphModel")
        if model is None and (diagram.text or "").strip():
            try:
                # Bounded inflate: a small compressed page must not expand without limit.
                inflated = zlib.decompressobj(-15).decompress(
                    base64.b64decode(diagram.text.strip()), MAX_INFLATED_BYTES
                )
                model = ElementTree.fromstring(unquote(inflated.decode("utf-8")))
            except (ValueError, zlib.error, ElementTree.ParseError):
                continue
        if model is not None:
            models.append((name, model))
    return models


def parse_drawio(data: str) -> list[tuple[str, Graph]]:
    """Parse a draw.io file into one graph per page."""
    root = ElementTree.fromstring(data)
    graphs: list[tuple[str, Graph]] = []
    for name, model in _drawio_models(root):
        # One pass in document order. A labelled shape is either a bare <mxCell value=...> or an
        # <object label=...> / <UserObject> wrapper whose child <mxCell> carries the geometry.
        cells: dict[str, dict[str, str]] = {}
        wrapped: set[int] = set()
        for element in model.iter():
            if element.tag in {"object", "UserObject"}:
                cell = element.find("mxCell")
                if cell is not None and element.get("id"):
                    wrapped.add(id(cell))
                    cells[element.get("id")] = {**cell.attrib, "value": element.get("label", "")}
            elif element.tag == "mxCell" and id(element) not in wrapped and element.get("id"):
                cells[element.get("id")] = dict(element.attrib)

        graph = Graph("draw.io diagram", title=name)
        edge_ids = {cid for cid, c in cells.items() if c.get("edge") == "1"}
        vertices = {
            cid: clean_label(c.get("value"))
            for cid, c in cells.items()
            if c.get("vertex") == "1" and c.get("parent") not in edge_ids
        }
        edge_labels: dict[str, str] = {}
        for cell in cells.values():
            if cell.get("vertex") == "1" and cell.get("parent") in edge_ids and cell.get("value"):
                edge_labels.setdefault(cell["parent"], clean_label(cell["value"]))
        for cid, label in vertices.items():
            parent = cells[cid].get("parent", "")
            group = vertices.get(parent) or None
            if label:
                graph.add_node(cid, label, group)
        for cid in edge_ids:
            cell = cells[cid]
            src, dst = cell.get("source"), cell.get("target")
            if not src or not dst or src not in vertices or dst not in vertices:
                continue
            for end in (src, dst):
                graph.add_node(end, vertices[end] or f"(unlabelled shape {end})")
            style = cell.get("style", "")
            directed = "endArrow=none" not in style
            both = directed and "startArrow=" in style and "startArrow=none" not in style
            graph.add_edge(
                Edge(src, dst, cell.get("value") or edge_labels.get(cid, ""), directed, both)
            )
        if not graph.is_empty():
            graphs.append((name, graph))
    return graphs


# ------------------------------------------------------------------- entry points


def chunks_from_source(
    source: str, language: str, name: str, start_line: int, end_line: int
) -> list[Chunk]:
    """Parse Mermaid or PlantUML text into chunks, falling back to the raw source."""
    graph = parse_mermaid(source) if language == "mermaid" else parse_plantuml(source)
    if graph is None or graph.is_empty():
        return _raw_chunks(source, name, language, start_line, end_line)
    return render_graph(graph, name, start_line, end_line)


def caption_chunk(path: str, caption: str, captioner: str) -> Chunk:
    """Wrap a model-written description of an image diagram as a diagram chunk."""
    name = PurePosixPath(path).name
    return Chunk(
        text=f"Architecture diagram (image): {name}\n{caption.strip()}",
        section=name,
        metadata={"diagram_kind": "image caption", "captioned_by": captioner},
        source_type=SourceType.DIAGRAM,
    )


def parse_diagram(path: str, text: str) -> ParsedDocument:
    pure = PurePosixPath(path)
    lowered = path.lower()
    line_count = max(1, len(text.splitlines()))
    chunks: list[Chunk]
    if lowered.endswith((".drawio", ".dio", ".drawio.xml")):
        pages = parse_drawio(text)
        chunks = []
        for page, graph in pages:
            chunks.extend(
                render_graph(graph, f"{pure.name} / {page}" if page else pure.name, 1, line_count)
            )
        kind = "drawio"
    elif pure.suffix.lower() in {".puml", ".plantuml", ".pu", ".iuml"} or "@startuml" in text:
        chunks = chunks_from_source(text, "plantuml", pure.stem, 1, line_count)
        kind = "plantuml"
    else:
        chunks = chunks_from_source(text, "mermaid", pure.stem, 1, line_count)
        kind = "mermaid"
    title = next((c.section for c in chunks if c.section), pure.stem)
    components = sorted({name for c in chunks for name in c.metadata.get("components", [])})
    return ParsedDocument(
        path, SourceType.DIAGRAM, title, chunks, {"format": kind, "components": components[:200]}
    )
