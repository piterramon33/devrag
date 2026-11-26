"""Find the files worth indexing and decide which kind of knowledge each one is."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from pathspec import GitIgnoreSpec

from ..models import SourceType

IGNORED_DIRS = frozenset(
    """
    .git .hg .svn node_modules .venv venv env __pycache__ dist build target out .idea .vscode
    .devrag .tox .mypy_cache .pytest_cache .ruff_cache vendor .next .nuxt .terraform coverage
    site-packages .gradle bin obj
    """.split()
)
IGNORED_FILES = frozenset(
    """
    package-lock.json yarn.lock pnpm-lock.yaml poetry.lock uv.lock Cargo.lock go.sum
    composer.lock Gemfile.lock .DS_Store
    """.split()
)
IGNORED_SUFFIXES = (".min.js", ".min.css", ".map", ".pyc", ".lock", ".snap")

DIAGRAM_EXTENSIONS = frozenset(
    {".mmd", ".mermaid", ".puml", ".plantuml", ".pu", ".iuml", ".drawio", ".dio"}
)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
DOC_EXTENSIONS = frozenset({".md", ".mdx", ".markdown", ".rst", ".txt", ".adoc"})
STRUCTURED_EXTENSIONS = frozenset({".json", ".yaml", ".yml"})
CODE_LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript", ".go": "go",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".cs": "csharp", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".hpp": "cpp", ".swift": "swift", ".scala": "scala", ".sh": "shell", ".bash": "shell",
    ".sql": "sql", ".tf": "terraform", ".proto": "protobuf", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".json": "json", ".gradle": "groovy", ".ps1": "powershell",
}  # fmt: skip
CODE_FILENAMES = {"Dockerfile": "dockerfile", "Makefile": "make", "Jenkinsfile": "groovy"}
DOC_FILENAMES = frozenset({"README", "CHANGELOG", "CONTRIBUTING", "RUNBOOK"})
INCIDENT_DIRS = frozenset(
    {"incidents", "incident", "postmortems", "postmortem", "post-mortems", "rca", "rcas", "outages"}
)
_INCIDENT_NAME = re.compile(
    r"(?:^|[-_ ])(?:inc|incident|postmortem|post-mortem|rca)[-_ ]?\d+", re.I
)
_INCIDENT_FRONTMATTER = re.compile(
    r"\A---\s*\n(?:.*\n)*?(?:type|kind)\s*:\s*[\"']?(?:incident|postmortem|post-mortem|rca)\b",
    re.I,
)
_SERVICE_DIRS = frozenset({"services", "apps", "packages", "microservices", "cmd"})


def language_for(path: str) -> str | None:
    pure = PurePosixPath(path)
    return CODE_FILENAMES.get(pure.name) or CODE_LANGUAGES.get(pure.suffix.lower())


def is_diagram_path(path: str) -> bool:
    lowered = path.lower()
    return PurePosixPath(lowered).suffix in DIAGRAM_EXTENSIONS or lowered.endswith(".drawio.xml")


def classify(path: str, head: str = "") -> SourceType | None:
    """Pick a source type from the relative path and the start of the file.

    Returns ``None`` for files devrag has no parser for. Images are handled
    separately by the pipeline because they need a captioner.
    """
    pure = PurePosixPath(path)
    suffix = pure.suffix.lower()
    if is_diagram_path(path):
        return SourceType.DIAGRAM
    in_incident_dir = any(part.lower() in INCIDENT_DIRS for part in pure.parts[:-1])
    if suffix in DOC_EXTENSIONS or (not suffix and pure.name.upper() in DOC_FILENAMES):
        if in_incident_dir and pure.stem.lower() not in {"readme", "index", "template"}:
            return SourceType.INCIDENT
        if _INCIDENT_NAME.search(pure.stem) or _INCIDENT_FRONTMATTER.match(head):
            return SourceType.INCIDENT
        return SourceType.DOCS
    if suffix in STRUCTURED_EXTENSIONS and in_incident_dir:
        return SourceType.INCIDENT
    if language_for(path):
        return SourceType.CODE
    return None


def infer_services(path: str) -> list[str]:
    """``services/checkout-api/app.py`` -> ``["checkout-api"]``."""
    parts = PurePosixPath(path).parts
    for index, part in enumerate(parts[:-2]):
        if part.lower() in _SERVICE_DIRS:
            return [parts[index + 1]]
    return []


def _load_spec(directory: Path, names: tuple[str, ...]) -> GitIgnoreSpec | None:
    lines: list[str] = []
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            try:
                lines.extend(candidate.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                continue
    return GitIgnoreSpec.from_lines(lines) if lines else None


def discover(root: Path, max_file_bytes: int = 1_000_000) -> Iterator[Path]:
    """Yield indexable files under ``root``, honouring ``.gitignore`` and ``.devragignore``.

    Symlinks are skipped so an ingest can never read outside the folder it was given.
    """
    root = root.resolve()
    if root.is_file():
        yield root
        return
    specs: list[tuple[str, GitIgnoreSpec]] = []

    def ignored(relative: str, is_dir: bool) -> bool:
        for base, spec in specs:
            if base and not relative.startswith(base + "/"):
                continue
            local = relative[len(base) + 1 :] if base else relative
            if spec.match_file(local + "/" if is_dir else local):
                return True
        return False

    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root).as_posix()
        relative_dir = "" if relative_dir == "." else relative_dir
        # Drop ignore files that belong to directories we have walked out of.
        specs[:] = [
            (base, spec)
            for base, spec in specs
            if not base or relative_dir == base or relative_dir.startswith(base + "/")
        ]
        spec = _load_spec(current_path, (".gitignore", ".devragignore"))
        if spec is not None:
            specs.append((relative_dir, spec))

        def rel(name: str, _dir: str = relative_dir) -> str:
            return f"{_dir}/{name}" if _dir else name

        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in IGNORED_DIRS
            and not (current_path / d).is_symlink()
            and not ignored(rel(d), True)
        )
        for name in sorted(filenames):
            path = current_path / name
            if name in IGNORED_FILES or name.lower().endswith(IGNORED_SUFFIXES):
                continue
            if path.is_symlink() or ignored(rel(name), False):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size == 0 or size > max_file_bytes:
                continue
            yield path
