"""Command-line interface: ``devrag ingest | search | ask | troubleshoot | onboard | ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .answer import Answer
from .config import Settings
from .engine import DevRag
from .evaluate import load_cases, run_eval
from .ingest.gitrepo import GitError
from .llm import LLMError
from .models import SearchFilters, SearchHit, SourceType
from .modes import Brief
from .retrieval import MODES
from .store import EmbedderMismatchError
from .textutil import truncate

_TYPES = [t.value for t in SourceType]


def _add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-t", "--type", action="append", choices=_TYPES, default=[], dest="types",
                        help="only this source type (repeatable)")  # fmt: skip
    parser.add_argument("-s", "--source", action="append", default=[], dest="sources",
                        help="only this source/corpus name (repeatable)")  # fmt: skip
    parser.add_argument("--path-prefix", default="", help="only files whose path starts with this")
    parser.add_argument("--service", default="", help="only content tagged with this service")


def _filters(args: argparse.Namespace) -> SearchFilters | None:
    filters = SearchFilters(
        [SourceType(t) for t in getattr(args, "types", [])],
        list(getattr(args, "sources", [])),
        getattr(args, "path_prefix", ""),
        getattr(args, "service", ""),
    )
    return None if filters.is_empty() else filters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devrag",
        description="Ask questions over your docs, code, architecture diagrams and incident reports.",
    )
    parser.add_argument("--version", action="version", version=f"devrag {__version__}")
    parser.add_argument("--db", help="index file (default: $DEVRAG_DB or .devrag/index.db)")
    parser.add_argument("--embedder", help="hashing (default) or fastembed[:model]")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="index a folder, a file or a git repository URL")
    ingest.add_argument("targets", nargs="+", help="local path or git URL")
    ingest.add_argument("--source", help="name for this corpus (default: folder or repo name)")
    ingest.add_argument("--type", choices=["auto", *_TYPES], default="auto",
                        help="treat every file as this type instead of detecting it")  # fmt: skip
    ingest.add_argument("--ref", help="branch or tag to fetch (git URLs only)")
    ingest.add_argument("--caption-images", action="store_true",
                        help="describe PNG/JPEG/WebP/GIF diagrams with Claude or Gemini")  # fmt: skip
    ingest.add_argument(
        "--no-prune", action="store_true", help="keep index entries for deleted files"
    )
    ingest.add_argument("--json", action="store_true")

    search = commands.add_parser("search", help="show the best-matching passages")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=8, help="number of results (default 8)")
    search.add_argument("--mode", choices=MODES, default="hybrid")
    search.add_argument("--json", action="store_true")
    _add_filters(search)

    ask = commands.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=8, help="passages to retrieve (default 8)")
    ask.add_argument(
        "--no-llm", action="store_true", help="extractive answer even if Claude is configured"
    )
    ask.add_argument("--json", action="store_true")
    _add_filters(ask)

    trouble = commands.add_parser(
        "troubleshoot", help="match an error or stack trace to incidents, runbooks and code"
    )
    trouble.add_argument("text", nargs="?", help="error text (or use --file, or pipe it on stdin)")
    trouble.add_argument("-f", "--file", help="read the error text from this file")
    trouble.add_argument("--no-llm", action="store_true")
    trouble.add_argument("--json", action="store_true")
    _add_filters(trouble)

    onboard = commands.add_parser(
        "onboard", help="build an onboarding brief for a service or topic"
    )
    onboard.add_argument(
        "topic", nargs="?", default="", help="service or topic (default: the whole codebase)"
    )
    onboard.add_argument("--no-llm", action="store_true")
    onboard.add_argument("--json", action="store_true")
    _add_filters(onboard)

    stats = commands.add_parser("stats", help="show what is indexed")
    stats.add_argument("--json", action="store_true")

    remove = commands.add_parser("remove", help="delete one source (corpus) from the index")
    remove.add_argument("source")

    evaluate = commands.add_parser("eval", help="measure retrieval quality against a question file")
    evaluate.add_argument("cases", help="YAML file of questions and expected paths")
    evaluate.add_argument("-k", type=int, default=5)
    evaluate.add_argument("--mode", choices=MODES, default="hybrid")
    evaluate.add_argument("--min-hit-rate", type=float, default=0.0,
                          help="exit with status 1 if hit@k is below this (for CI)")  # fmt: skip
    evaluate.add_argument("--json", action="store_true")

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _print_hits(hits: list[SearchHit]) -> None:
    if not hits:
        print("No matches.")
    for rank, hit in enumerate(hits, 1):
        print(f"{rank}. {hit.citation}  [{hit.source_type.value}]  {hit.section or hit.title}")
        _, _, body = hit.text.partition("\n")
        print(f"   {truncate(body or hit.text, 220)}")


def _print_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _print_answer(answer: Answer) -> None:
    print(answer.text)
    if answer.mode == "llm":
        print("\nSources:")
        for citation in answer.citations:
            hit = citation.hit
            print(
                f"  [{citation.n}] {hit.citation}  ({hit.source_type.value}) {hit.section or hit.title}"
            )
    if answer.mode != "none":
        mode = f"llm: {answer.model}" if answer.mode == "llm" else answer.mode
        print(f"\n(mode: {mode}, confidence: {answer.confidence})")
    _print_warnings(answer.warnings)


def _print_brief(brief: Brief) -> None:
    print(brief.text)
    if brief.mode == "llm":
        print("\nSources:")
        for citation in brief.citations:
            hit = citation.hit
            print(
                f"  [{citation.n}] {hit.citation}  ({hit.source_type.value}) {hit.section or hit.title}"
            )
    _print_warnings(brief.warnings)


def _read_problem(args: argparse.Namespace) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8", errors="replace")
    if args.text:
        return args.text
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise ValueError("Give the error text as an argument, with --file, or on stdin.")


def _run(args: argparse.Namespace, settings: Settings) -> int:
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port)
        return 0

    with DevRag(settings) as rag:
        if args.command == "ingest":
            forced = None if args.type == "auto" else SourceType(args.type)
            failed = False
            reports = []
            for target in args.targets:
                report = rag.ingest(
                    target, source=args.source, forced_type=forced, ref=args.ref,
                    caption_images=args.caption_images, prune=not args.no_prune,
                )  # fmt: skip
                reports.append(report.to_dict())
                failed = failed or bool(report.errors)
                if not args.json:
                    kinds = (
                        ", ".join(f"{n} {kind}" for kind, n in sorted(report.documents.items()))
                        or "nothing new"
                    )
                    print(
                        f"{report.source}: indexed {kinds} ({report.chunks} chunks); "
                        f"{report.unchanged} unchanged, {report.removed} removed, {report.skipped} skipped"
                        + (f"; commit {report.commit[:10]}" if report.commit else "")
                    )
                    for path, error in report.errors:
                        print(f"  error: {path}: {error}", file=sys.stderr)
                    _print_warnings(report.warnings)
            if args.json:
                _print_json(reports)
            return 1 if failed else 0

        if args.command == "search":
            hits = rag.search(args.query, k=args.k, filters=_filters(args), mode=args.mode)
            _print_json([h.to_dict() for h in hits]) if args.json else _print_hits(hits)
        elif args.command == "ask":
            answer = rag.ask(
                args.question, k=args.k, filters=_filters(args), use_llm=not args.no_llm
            )
            _print_json(answer.to_dict()) if args.json else _print_answer(answer)
        elif args.command == "troubleshoot":
            brief = rag.troubleshoot(_read_problem(args), _filters(args), use_llm=not args.no_llm)
            _print_json(brief.to_dict()) if args.json else _print_brief(brief)
        elif args.command == "onboard":
            brief = rag.onboard(args.topic, _filters(args), use_llm=not args.no_llm)
            _print_json(brief.to_dict()) if args.json else _print_brief(brief)
        elif args.command == "stats":
            stats = rag.stats()
            if args.json:
                _print_json(stats)
            else:
                print(f"Index: {settings.db_path}")
                print(
                    f"Embedder: {stats['embedder'] or '(empty index)'}   Answers: {stats['answer_mode']}"
                )
                print(f"Documents: {stats['total_documents']}   Chunks: {stats['total_chunks']}")
                for kind in _TYPES:
                    if kind in stats["documents"] or kind in stats["chunks"]:
                        print(
                            f"  {kind:<9} {stats['documents'].get(kind, 0):>5} documents {stats['chunks'].get(kind, 0):>6} chunks"
                        )
                for source in stats["sources"]:
                    print(
                        f"Source '{source['source']}': {source['documents']} documents, last ingested {source['last_ingested']}"
                    )
        elif args.command == "remove":
            removed = rag.store.delete_source(args.source)
            print(f"Removed {removed} documents from source '{args.source}'.")
            return 0 if removed else 1
        elif args.command == "eval":
            result = run_eval(rag.retriever, load_cases(Path(args.cases)), k=args.k, mode=args.mode)
            if args.json:
                _print_json(result)
            else:
                for row in result["results"]:
                    status = f"rank {row['rank']}" if row["rank"] else "MISS  "
                    print(f"{status:<8} {row['question']}")
                    if not row["rank"]:
                        print(f"         expected {row['expected']}, got {row['top']}")
                print(
                    f"\n{result['cases']} questions ({result['mode']}): hit@1 {result['hit_at_1']:.0%}, "
                    f"hit@{result['k']} {result['hit_at_k']:.0%}, MRR {result['mrr']:.3f}"
                )
            return 0 if result["hit_at_k"] >= args.min_hit_rate else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    settings = Settings.from_env().with_overrides(
        db_path=Path(args.db) if args.db else None, embedder=args.embedder
    )
    try:
        return _run(args, settings)
    except (FileNotFoundError, ValueError, GitError, LLMError, EmbedderMismatchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
