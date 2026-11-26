"""Fetch a git repository into a local cache so it can be ingested like a folder."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

_URL = re.compile(r"^(?:https?://|ssh://|git://|file://|git@[\w.-]+:)", re.IGNORECASE)


class GitError(RuntimeError):
    pass


def is_git_url(value: str) -> bool:
    return bool(_URL.match(value.strip()))


def repo_name(url: str) -> str:
    """``https://github.com/acme/checkout.git`` -> ``acme/checkout``."""
    trimmed = re.sub(r"\.git/?$", "", url.strip().rstrip("/"))
    trimmed = re.sub(r"^(?:\w+://)?(?:[^@/]+@)?", "", trimmed)
    parts = [p for p in re.split(r"[/:\\]", trimmed) if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "repo")


def _git(args: list[str], cwd: Path | None = None) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        result = subprocess.run(
            ["git", "-c", "core.longpaths=true", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except FileNotFoundError as exc:
        raise GitError("git is not installed or not on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {args[0]} timed out.") from exc
    if result.returncode != 0:
        raise GitError(f"git {args[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def fetch_repo(url: str, cache_dir: Path, ref: str | None = None) -> tuple[Path, str]:
    """Shallow-clone ``url`` (or refresh an earlier clone). Returns ``(path, commit_sha)``."""
    url = url.strip()
    if not is_git_url(url) or url.startswith("-"):
        raise GitError(f"Not a supported git URL: {url!r}")
    if ref is not None and (ref.startswith("-") or not re.fullmatch(r"[\w./-]+", ref)):
        raise GitError(f"Not a valid git ref: {ref!r}")
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    # A short folder name: Windows limits whole paths to 260 characters by default.
    slug = re.sub(r"[^\w.-]+", "-", repo_name(url).rsplit("/", 1)[-1]).strip("-")[:32] or "repo"
    dest = cache_dir / f"{slug}-{digest}"
    if (dest / ".git").is_dir():
        _git(["fetch", "--depth", "1", "origin", ref or "HEAD"], cwd=dest)
        _git(["reset", "--hard", "FETCH_HEAD"], cwd=dest)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        args = ["clone", "--depth", "1"]
        if ref:
            args += ["--branch", ref]
        _git([*args, "--", url, str(dest)])
    return dest, _git(["rev-parse", "HEAD"], cwd=dest)
