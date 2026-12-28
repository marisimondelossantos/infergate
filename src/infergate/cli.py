"""Command-line interface for infergate."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from infergate import __version__
from infergate.app import create_app
from infergate.bench import format_markdown_table, run_benchmark
from infergate.embedder import create_embedder
from infergate.providers import MockProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infergate",
        description="OpenAI-compatible AI gateway with routing, caching, guardrails, and OTel.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--embedder",
        choices=("fastembed", "hash"),
        default="fastembed",
        help="Embedding backend for semantic caching (default: fastembed).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI gateway server.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--cache-db", type=Path, default=Path(".infergate/cache.db"))
    p_serve.add_argument("--trace-path", type=Path, default=Path(".infergate/traces.jsonl"))
    p_serve.add_argument("--mock", action="store_true", help="Use deterministic MockProvider.")

    p_bench = sub.add_parser("bench", help="Run the 60-request mixed workload benchmark.")
    p_bench.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "bench":
        rows = run_benchmark(embedder_kind=args.embedder)
        if args.json:
            print(json.dumps([r.model_dump() for r in rows], indent=2))
        else:
            print(format_markdown_table(rows))
        return 0

    if args.command == "serve":
        embedder = create_embedder(args.embedder)
        provider = MockProvider() if args.mock else None
        app = create_app(
            provider=provider,
            embedder=embedder,
            cache_db=args.cache_db,
            trace_path=args.trace_path,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
