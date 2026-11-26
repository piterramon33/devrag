"""Ingestion pipeline: discovery, incremental updates, pruning, error isolation, git."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from devrag.engine import DevRag
from devrag.ingest.discovery import discover
from devrag.ingest.gitrepo import GitError, fetch_repo, is_git_url, repo_name
from devrag.models import SearchFilters, SourceType


def write(root: Path, relative: str, content: str | bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "shop"
    write(root, "docs/guide.md", "# Guide\n\nDeploy with acmectl.\n")
    write(root, "services/billing/app.py", "def charge():\n    return 1\n")
    write(
        root,
        "incidents/2026-01-02-outage.md",
        "# Billing outage\n\n## Root cause\n\nA bad deploy.\n",
    )
    write(root, "arch/flow.mmd", "flowchart LR\n  A[Web] --> B[Billing]\n")
    return root


def test_discover_honours_gitignore_and_skips_junk(project: Path):
    write(project, ".gitignore", "secret.md\ngenerated/\n")
    write(project, "secret.md", "# hidden\n")
    write(project, "generated/out.md", "# hidden\n")
    write(project, "node_modules/pkg/index.js", "x")
    write(project, "services/billing/.gitignore", "local.py\n")
    write(project, "services/billing/local.py", "x = 1\n")
    write(project, "package-lock.json", "{}")
    write(project, "empty.md", "")
    found = {p.relative_to(project).as_posix() for p in discover(project)}
    assert found == {".gitignore", "services/billing/.gitignore", "docs/guide.md",
                     "services/billing/app.py", "incidents/2026-01-02-outage.md", "arch/flow.mmd"}  # fmt: skip


def test_ingest_classifies_all_four_types_and_tags_services(project: Path, empty_rag: DevRag):
    write(project, "logo.png", b"\x89PNG\r\n\x1a\n\x00\x00")
    write(project, "blob.md", b"binary\x00content")
    report = empty_rag.ingest(project)
    assert report.source == "shop"
    assert report.documents == {"docs": 1, "code": 1, "incident": 1, "diagram": 1}
    assert report.skipped == 2 and not report.errors
    code = empty_rag.search("charge", filters=SearchFilters(service="billing"))
    assert [h.path for h in code] == ["services/billing/app.py"]
    assert code[0].doc_metadata["services"] == ["billing"]


def test_reingest_is_incremental_and_prunes_deleted_files(project: Path, empty_rag: DevRag):
    empty_rag.ingest(project)
    again = empty_rag.ingest(project)
    assert again.indexed == 0 and again.unchanged == 4

    write(project, "docs/guide.md", "# Guide\n\nDeploy with the new shipit tool.\n")
    (project / "arch" / "flow.mmd").unlink()
    changed = empty_rag.ingest(project)
    assert changed.documents == {"docs": 1}
    assert changed.unchanged == 2 and changed.removed == 1
    assert empty_rag.search("shipit")[0].path == "docs/guide.md"
    assert empty_rag.search("acmectl") == []
    assert empty_rag.search("Billing", filters=SearchFilters([SourceType.DIAGRAM])) == []
    assert empty_rag.stats()["total_documents"] == 3


def test_no_prune_keeps_deleted_files_and_shared_source_name_is_guarded(
    project: Path, empty_rag: DevRag, tmp_path: Path
):
    empty_rag.ingest(project)
    (project / "arch" / "flow.mmd").unlink()
    assert empty_rag.ingest(project, prune=False).removed == 0
    assert empty_rag.stats()["total_documents"] == 4

    other = tmp_path / "elsewhere"
    write(other, "notes.md", "# Notes\n\nUnrelated.\n")
    report = empty_rag.ingest(other, source="shop")
    assert report.removed == 0 and report.warnings, "a different folder must not prune this source"
    assert empty_rag.stats()["total_documents"] == 5


def test_one_bad_file_does_not_stop_the_run(project: Path, empty_rag: DevRag):
    write(project, "incidents/broken.json", "{not json")
    report = empty_rag.ingest(project)
    assert report.indexed == 4
    assert [path for path, _ in report.errors] == ["incidents/broken.json"]


def test_forced_type_single_file_and_missing_path(project: Path, empty_rag: DevRag):
    report = empty_rag.ingest(
        project / "docs" / "guide.md", forced_type=SourceType.INCIDENT, source="one"
    )
    assert report.documents == {"incident": 1}
    assert empty_rag.search("acmectl")[0].source_type is SourceType.INCIDENT
    with pytest.raises(FileNotFoundError):
        empty_rag.ingest(project / "nope")


def test_remove_source(project: Path, empty_rag: DevRag):
    empty_rag.ingest(project)
    assert empty_rag.store.delete_source("shop") == 4
    assert empty_rag.stats()["total_chunks"] == 0
    assert empty_rag.search("acmectl") == []


class FakeCaptioner:
    name = "fake-captioner"

    def caption(self, path: Path) -> str:
        return "Components: Web, Billing.\nWeb -> Billing: REST"


def test_image_diagrams_need_a_captioner(project: Path, empty_rag: DevRag):
    from devrag.ingest import ingest_path

    write(project, "arch/overview.png", b"\x89PNG\r\n\x1a\n\x00\x00fake")
    report = ingest_path(empty_rag.store, empty_rag.embedder, project, captioner=FakeCaptioner())
    assert report.documents["diagram"] == 2
    hit = empty_rag.search("Web Billing REST", filters=SearchFilters(path_prefix="arch/overview"))[
        0
    ]
    assert hit.path == "arch/overview.png" and hit.source_type is SourceType.DIAGRAM
    assert hit.metadata["captioned_by"] == "fake-captioner"
    assert "Web -> Billing: REST" in hit.text
    # Without a captioner the image is skipped, and the earlier caption is pruned.
    assert ingest_path(empty_rag.store, empty_rag.embedder, project).removed == 1


def test_git_url_helpers():
    assert is_git_url("https://github.com/acme/checkout.git")
    assert is_git_url("git@github.com:acme/checkout.git")
    assert not is_git_url("./local/folder")
    assert repo_name("https://github.com/acme/checkout.git") == "acme/checkout"
    assert repo_name("git@github.com:acme/checkout.git") == "acme/checkout"
    with pytest.raises(GitError):
        fetch_repo("--upload-pack=evil", Path("unused"))
    with pytest.raises(GitError):
        fetch_repo("https://example.com/a/b.git", Path("unused"), ref="--evil")


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_ingest_from_git_repository(project: Path, empty_rag: DevRag, tmp_path: Path):
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=project, check=True, capture_output=True,
        )  # fmt: skip

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "initial")
    report = empty_rag.ingest(project.as_uri(), source="acme/shop")
    assert report.indexed == 4 and report.commit and len(report.commit) == 40
    hit = empty_rag.search("acmectl")[0]
    assert hit.source == "acme/shop"
    assert hit.doc_metadata["commit"] == report.commit

    # A later commit: re-ingesting the same URL refreshes the cached clone in place.
    write(project, "docs/guide.md", "# Guide\n\nDeploy with the new shipit tool.\n")
    (project / "arch" / "flow.mmd").unlink()
    git("add", "-A")
    git("commit", "-q", "-m", "second")
    refreshed = empty_rag.ingest(project.as_uri(), source="acme/shop")
    assert refreshed.commit != report.commit
    assert refreshed.documents == {"docs": 1} and refreshed.removed == 1
    assert refreshed.unchanged == 2
    assert empty_rag.search("shipit")[0].doc_metadata["commit"] == refreshed.commit
    assert empty_rag.search("acmectl") == []
    assert len(list((tmp_path / "repos").iterdir())) == 1, "one cached clone, reused"
